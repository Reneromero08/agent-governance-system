"""test_holo_v5_boundary_law.py - Strict -W error tests for Track 3 + Track 2 (Phases 16-21):
Unified Boundary-Crossing Law (58/58 pure zero-Mathlib Lean 4.37.1 theorems +
all 5 empirical falsifier/negative-control suites + CatOS v4.36/v4.37/v4.38/v4.39 +
Factorization-vs-E_k Ladder + 3-Layer Top-Shell Compass + Phase-21 Three-Strike Suite:
Gate-then-Barycenter minimax optimality, Polynomial Unbiased Walsh up to T=22+,
Native EigenBuddy Literal Weight Compiler & From-Scratch Trained Hybrid Arena +
Ed25519 proof-carrying seal/load/tamper check + live EigenBuddyRuntimeV5 policy gate).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from EIGEN_HOLO.eigen_buddy.core import EigenBuddyRuntimeV5
from EIGEN_HOLO.holo.container import (
    ALIGN_4K,
    HoloDriveV5,
    HoloIntegrityError,
    attach_proof_bundle,
    compile_literal_eigenbuddy_weights,
    compute_gate_then_barycenter_cat0,
    compute_support_normalized_cat0_barycenter,
    find_verified_lean_binary,
    generate_ed25519_keypair,
    load_and_verify_boundary_law_cartridge,
    pack_generic_rq16_ed25_cartridge,
    pigeonhole_amari_ceiling,
    qemu_toolchain_available,
    run_phase21_three_strike_suite,
    run_qemu_appliance_rpc,
    run_three_layer_support_normalized_compass_benchmark,
    seal_boundary_law_proof_cartridge,
    sign_holo_drive,
    verify_all_2n_exterior_phi_rigidity,
    verify_all_2n_ge10_wedge_and_rank_rigidity,
    verify_boundary_law_lean,
    verify_catos_v436_sym5_alt6_bridge,
    verify_catos_v437_bipartite_and_cook_mertz_e4_bridge,
    verify_cook_mertz_f7_quartic_e5_and_height2_law,
    verify_lean_source_file,
    verify_track1_field_lift_obstruction_suite,
    verify_unified_boundary_law,
)
from EIGEN_HOLO.holo.container import boundary_law_v5
from EIGEN_HOLO.holo.container.cli import run_cli
from EIGEN_HOLO.holo.container.spec_v5 import HFS5_TAMPER_DETECTED


def test_boundary_law_lean_437_all_100_theorems_zero_warnings() -> None:
    res = verify_boundary_law_lean(run_compiler=True)
    assert res["ok"] is True
    assert res["lean_executed"] is True
    assert res["lean_version"] == "4.37.1"
    assert res["non_ascii_bytes"] == 0
    assert res["zero_sorry"] is True
    assert res["zero_native_decide"] is True
    assert res["zero_bv_decide"] is True
    assert res["forbidden_source_constructs"] == []
    assert res["n_declared_theorems"] == 100
    assert res["returncode"] == 0
    assert res["stderr_lines"] == []
    assert res["warning_count"] == 0
    assert res["n_axiom_reports"] == 100
    assert res["zero_sorryAx"] is True
    assert res["zero_nonstandard_axioms"] is True
    assert res["forbidden_axioms"] == []
    assert res["parse_errors"] == []


def test_holo_v5_proof_gate_fails_closed_without_lean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Explicit run_compiler=False / run_lean=False / --no-lean MUST fail closed
    no_comp = verify_boundary_law_lean(run_compiler=False)
    assert no_comp["ok"] is False
    assert no_comp["lean_executed"] is False

    with pytest.raises(ValueError, match="run_lean=False"):
        verify_unified_boundary_law(run_lean=False)
    with pytest.raises(ValueError, match="run_lean=False"):
        seal_boundary_law_proof_cartridge(tmp_path / "forbidden.holo", run_lean=False)
    assert not (tmp_path / "forbidden.holo").exists()

    rt = EigenBuddyRuntimeV5(tmp_path / "rt_fail_closed")
    with pytest.raises(ValueError, match="run_lean=False"):
        rt.seal_boundary_law_cartridge(run_lean=False)

    with pytest.raises(SystemExit) as cli_nolean:
        run_cli(["boundary-law", "--no-lean"])
    assert cli_nolean.value.code != 0
    _ = capsys.readouterr()

    # 2. Wrong-version or spoofed Lean binary MUST be rejected (no silent fallback!)
    fake_490 = tmp_path / "fake_lean_490.sh"
    fake_490.write_text("#!/bin/sh\necho 'Lean (version 4.9.0, commit deadbeef)'\n", encoding="utf-8")
    fake_490.chmod(0o755)
    assert find_verified_lean_binary(explicit=fake_490) is None
    res_wrong = verify_boundary_law_lean(lean_bin=fake_490, run_compiler=True)
    assert res_wrong["ok"] is False
    assert res_wrong["lean_executed"] is False

    monkeypatch.setenv("THOUGHT_LEAN_BIN", "/bin/true")
    assert find_verified_lean_binary() is None
    monkeypatch.delenv("THOUGHT_LEAN_BIN", raising=False)

    # 3. Missing Lean binary MUST fail closed across verifier, sealer, and CLI exit code
    with monkeypatch.context() as mp:
        mp.setattr(boundary_law_v5, "_find_lean_bin", lambda explicit=None: None)
        res_missing = verify_boundary_law_lean(run_compiler=True)
        assert res_missing["ok"] is False
        assert res_missing["lean_executed"] is False

        uni_missing = verify_unified_boundary_law(run_lean=True, n_mc=10)
        assert uni_missing["ok"] is False
        assert uni_missing["lean_verified"] is False

        with pytest.raises(RuntimeError, match="live Lean 4.37.1 verification failed"):
            seal_boundary_law_proof_cartridge(tmp_path / "missing_lean.holo", run_lean=True, n_mc=10)
        assert not (tmp_path / "missing_lean.holo").exists()

        rc_missing = run_cli(["boundary-law", "--n-mc", "10"])
        assert rc_missing == 1
        cli_missing = json.loads(capsys.readouterr().out)
        assert cli_missing["ok"] is False
        assert cli_missing["lean_verified"] is False

    # 4. Live Lean 4.37.1 negative controls on standalone .lean files (sorry, warning, axiom, #eval, missing print)
    bad_cases = {
        "sorry_proof.lean": "theorem t_sorry : 1 = 2 := by sorry\n#print axioms t_sorry\n",
        "unused_warn.lean": "theorem t_warn (x : Nat) : 1 = 1 := rfl\n#print axioms t_warn\n",
        "extra_axiom.lean": "axiom bogus : False\ntheorem t_ax : False := bogus\n#print axioms t_ax\n",
        "eval_spoof.lean": "theorem t_eval : 1 = 1 := rfl\n#eval IO.println \"'t_eval' does not depend on any axioms\"\n#print axioms t_eval\n",
        "missing_print.lean": "theorem t_a : 1 = 1 := rfl\ntheorem t_b : 2 = 2 := rfl\n#print axioms t_a\n",
    }
    for fname, body in bad_cases.items():
        lp = tmp_path / fname
        lp.write_text(body, encoding="utf-8")
        r_bad = verify_lean_source_file(lp, min_theorems=1)
        assert r_bad["ok"] is False, f"{fname} unexpectedly passed Lean verification"

    # 5. Forged Ed25519-signed boundary-law cartridge with lean_executed=False MUST fail closed on load
    priv, pub = generate_ed25519_keypair()
    forged_p = tmp_path / "forged_no_lean_cartridge.holo"
    drv = HoloDriveV5.create(forged_p, note="forged boundary law without lean")
    try:
        fake_lean_core = {
            "lean_toolchain": "4.37.1",
            "lean_version": "4.37.1",
            "sha256": "a" * 64,
            "source_sha256": "a" * 64,
            "n_declared_theorems": 100,
            "n_theorems": 100,
            "n_axiom_reports": 0,
            "returncode": None,
            "warning_count": None,
            "zero_sorry": True,
            "zero_native_decide": True,
            "zero_bv_decide": True,
            "zero_sorryAx": False,
            "zero_nonstandard_axioms": False,
            "forbidden_axioms": [],
            "lean_executed": False,
            "ok": True,
        }
        drv.put_slot(
            "boundary_law",
            "audit_json",
            json.dumps({"ok": True, "lean_437_formal_core": fake_lean_core}).encode("utf-8"),
        )
        attach_proof_bundle(
            drv,
            proof_id="UnifiedBoundaryLawV5.all_100_theorems",
            claim="forged without running lean",
            lean_receipt=fake_lean_core,
            negative_controls=[{"name": f"c{i}", "passed": True} for i in range(11)],
            require_lean_verified=False,
        )
        drv.commit(note="forged commit")
    finally:
        drv.close()
    sign_holo_drive(forged_p, priv, signer_id="forger", require_valid_proof_bundle=False)
    with pytest.raises(HoloIntegrityError) as e_load:
        load_and_verify_boundary_law_cartridge(forged_p, pub)
    assert e_load.value.rc == HFS5_TAMPER_DETECTED
    with pytest.raises(HoloIntegrityError):
        rt.load_boundary_law_cartridge(forged_p, pub)

    # 6. Runtime policy gate rejects spoofed in-memory cert lacking lean_executed/lean_verified
    rt._boundary_law_cert = {"ok": True, "proof_id": "forged", "n_lean_theorems": 100}
    spoof_dec = rt.gate_action_by_boundary_law(
        "merge_consolidation_check",
        {"k_specialists": 3, "merge_mode": "cat0_barycenter"},
    )
    assert spoof_dec["allowed"] is False and spoof_dec["law"] == "PRECONDITION"


def test_catos_v436_sym5_alt6_pure_numpy_bridge() -> None:
    br = verify_catos_v436_sym5_alt6_bridge()
    assert br["ok"] is True
    assert br["exact_integer_gibbs_strict_ok"] is True
    s5 = br["sym5_exhaustive_32768"]
    a6 = br["alt6_exhaustive_32768_pfaffian"]
    assert s5["failures"] == 0 and s5["total"] == 32768
    assert s5["exact_amari_truncation_order"] == 3
    assert s5["exact_truncation_linf"] <= 1e-13
    assert a6["failures"] == 0 and a6["total"] == 32768
    assert a6["exact_amari_truncation_order"] == 3
    assert a6["exact_truncation_linf"] <= 1e-13


def test_catos_v437_alt8_and_cook_mertz_f5_cubic_e4_emergence() -> None:
    br = verify_catos_v437_bipartite_and_cook_mertz_e4_bridge()
    assert br["ok"] is True
    a8 = br["alt8_bipartite_stella_sym8"]
    assert a8["failures"] == 0
    assert a8["exact_amari_truncation_order"] == 4
    assert a8["E4_fraction"] > 0.15
    assert a8["exact_truncation_linf"] <= 1e-13

    cm = br["cook_mertz_f5_cubic_e4_emergence"]
    mono = cm["factored_monomial_x1x2x3"]
    sym = cm["nonfactored_sym_x1x2x3_plus_e2"]
    cub = cm["nonfactored_x1x2x3_plus_x1cube"]
    assert mono["closure_fails"] == 0 and mono["support_nnz"] == 225 and mono["E4_fraction"] <= 1e-9
    assert sym["closure_fails"] == 0 and sym["support_nnz"] == 625 and sym["E4_fraction"] >= 0.45
    assert cub["closure_fails"] == 0 and cub["support_nnz"] == 465 and cub["E4_fraction"] >= 0.35
    assert mono["I_s1_x_bits"] <= 1e-12 and sym["I_s1_x_bits"] <= 1e-12
    assert br["catos_v437_witness_cartridge_pool"]["ok"] is True


def test_cook_mertz_f7_quartic_e5_and_height2_law() -> None:
    br = verify_cook_mertz_f7_quartic_e5_and_height2_law(n_samples=250_000, seed=20261225)
    assert br["ok"] is True
    fac = br["f7_d4_factored_monomial_x1x2x3x4"]
    nf = br["f7_d4_nonfactored_sym_x1x2x3x4_plus_e3"]
    assert fac["closure_fails"] == 0 and fac["support_nnz"] < 2500 and fac["E5_fraction"] <= 1e-6
    assert nf["closure_fails"] == 0 and nf["support_nnz"] > 16500 and nf["E5_fraction"] >= 0.45
    assert nf["E2_fraction"] <= 0.01
    assert br["f7_d4_e5_signal_to_null_ratio"] >= 100.0
    h2 = br["height2_f4_treeeval"]
    assert h2["affine_conjugacy_invariant"] is True
    assert h2["factored"]["closure_fails"] == 0


def test_three_layer_support_normalized_compass_benchmark_and_decoy_rejection(capsys) -> None:
    # Pigeonhole Amari Ceiling Law checks (k_max(T, q) = T - ceil(T / q))
    assert pigeonhole_amari_ceiling(6, 2) == 3
    assert pigeonhole_amari_ceiling(8, 2) == 4
    assert pigeonhole_amari_ceiling(6, 5) == 4
    assert pigeonhole_amari_ceiling(6, 7) == 5

    res = run_three_layer_support_normalized_compass_benchmark(
        seed=20261225,
        n_f7_samples=200_000,
        n_track2_seeds=30,
    )
    assert res["ok"] is True
    d1 = res["domain1_cook_mertz_treeeval"]
    assert d1["ctop_perfect_100pct_separation"] is True
    assert d1["raw_G_geom_fooled_by_factored_holes"] is True
    assert d1["raw_Omega_fooled_by_uniform_null"] is True
    assert d1["F5_d3_factored_x1x2x3"]["C_top"] == 0.0
    assert d1["F7_d4_factored_x1x2x3x4"]["C_top"] == 0.0
    assert d1["F4_d2_1bit_LSB"]["C_top"] == 0.0
    assert d1["F5_d3_nonfac_x1x2x3_plus_e2"]["C_top"] > 0.15
    assert d1["F7_d4_nonfac_x1x2x3x4_plus_e3"]["C_top"] > 0.20
    assert d1["F7_height2_nonfac_v438"]["C_top"] > 0.03

    d2 = res["domain2_catos_f2_witnesses"]
    assert d2["m4_t8_stella_sub_pigeonhole"]["regime"] == "REGIME_3A_SUB_PIGEONHOLE_HIGHER_ORDER"
    assert d2["alt8_t8_v437_exact"]["regime"] == "REGIME_3B_CEILING_SATURATING_TOP_SHELL"
    assert d2["t6_cloned_hole_decoy"]["regime"] == "REGIME_1_PAIRWISE_OR_HOLE_TRAP"
    assert d2["t6_cloned_hole_decoy"]["C_top"] == 0.0 and d2["t6_cloned_hole_decoy"]["C_high"] == 0.0
    assert d2["m5_sym5_v433_v434_basins"]["ok"] is True

    d3 = res["domain3_track2_eigenbuddy_cat0_consolidation"]
    assert d3["ctop_proportional_max_decoy_drift"] <= 1e-12
    assert d3["gate_then_barycenter_max_decoy_drift"] <= 1e-12
    assert d3["mse_improvement_factor_vs_raw_Ggeom"] >= 15.0
    assert d3["gate_then_barycenter_gain_vs_raw_Ggeom"] >= 25.0
    assert abs(d3["clean_no_decoy_control_mse"]["gate_then_barycenter"] - d3["clean_no_decoy_control_mse"]["uniform"]) <= 1e-6
    assert d3["adversarial_decoy_heldout_mse"]["ctop_proportional"] < d3["adversarial_decoy_heldout_mse"]["ctop_softmax"]

    # Direct sub-pigeonhole fallback check on compute_support_normalized_cat0_barycenter
    m_a = np.ones((4, 4), dtype=np.float64)
    m_b = 3.0 * np.ones((4, 4), dtype=np.float64)
    m_dec = 999.0 * np.ones((4, 4), dtype=np.float64)
    fb = compute_support_normalized_cat0_barycenter(
        [m_a, m_b, m_dec],
        primary_scores=[0.0, 0.0, 0.0],
        fallback_scores=[1.0, 1.0, 0.0],
    )
    assert fb["weight_source"] == "fallback_proportional"
    assert fb["n_decoys_zeroed"] == 1
    assert np.allclose(fb["barycenter"], 2.0 * np.ones((4, 4)))

    # CLI smoke test for `compass-3layer`
    rc = run_cli(["compass-3layer", "--n-f7-samples", "150000", "--n-track2-seeds", "15"])
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["ok"] is True


def test_phase21_three_strike_suite_poly_walsh_and_native_hybrid_arena(capsys) -> None:
    # Strike 1: Gate-then-Barycenter attains exact Cauchy-Schwarz factor 1.0 and 0 decoy drift
    m1 = np.ones((4, 4), dtype=np.float64)
    m2 = 5.0 * np.ones((4, 4), dtype=np.float64)
    m_bad = -9999.0 * np.ones((4, 4), dtype=np.float64)
    gtb = compute_gate_then_barycenter_cat0([m1, m2, m_bad], primary_scores=[0.05, 0.95, 0.0])
    assert gtb["n_survivors"] == 2 and gtb["n_decoys_zeroed"] == 1
    assert gtb["cauchy_schwarz_variance_factor"] == 1.0
    assert np.allclose(gtb["barycenter"], 3.0 * np.ones((4, 4)))

    # Strike 3A: Direct literal weight compilation (0 grad steps, 100% exact)
    lit = compile_literal_eigenbuddy_weights(mod_p=11, parity_bits=4, kv_dim=16)
    assert lit["ok"] is True and lit["grad_steps"] == 0
    assert lit["mod_add_complex_phase"]["exact_accuracy"] == 1.0
    assert lit["parity_relu_mlp"]["exact_accuracy"] == 1.0
    assert lit["hadamard_kv_associative"]["max_abs_err"] <= 1e-12

    # Full Phase-21 Three-Strike Suite (Strike 2 T=4..22+ unbiased Walsh + Strike 3B native hybrid arena)
    suite = run_phase21_three_strike_suite(seed=20261225, n_arena_seeds=6)
    assert suite["ok"] is True
    s2 = suite["strike2_polynomial_unbiased_walsh"]
    assert s2["ok"] is True
    assert s2["m4_stella_exact"]["W4_walsh_unbiased"] == 0.0
    assert s2["t6_uniform_odd_null"]["poly_compass_score"] <= 1e-4
    assert s2["t6_cloned_decoy"]["f2_full_rank"] is False
    assert s2["t6_cloned_decoy"]["poly_compass_score"] == 0.0
    assert s2["alt8_t8_8k"]["W4_walsh_unbiased"] > 0.0002
    if s2["catos_v439_m6_t22_audit"]["present"]:
        t22 = s2["catos_v439_m6_t22_audit"]
        assert t22["ok"] is True
        assert t22["catos_m6_sym2_f8_t22_exact"]["f2_affine_rank"] == 21
        assert t22["W4_signal_to_random_ratio"] > 15.0
        assert t22["cloned_slot_t22_decoy"]["poly_compass_score"] == 0.0

    s3 = suite["strike3b_native_eigenbuddy_hybrid_arena"]
    assert s3["ok"] is True
    assert s3["blind_two_channel_perfect_7of7_seeds"] == "6/6"
    assert s3["gate_then_barycenter_max_decoy_drift"] <= 1e-12
    assert s3["poisoned_pool_virgin_eval"]["gate_then_barycenter"]["mean_virgin_acc"] >= 0.85
    assert s3["poisoned_pool_virgin_eval"]["gate_then_barycenter"]["mean_virgin_acc"] == (
        s3["clean_pool_virgin_eval"]["uniform_clean"]["mean_virgin_acc"]
    )

    # CLI smoke test for `phase21-strikes`
    rc = run_cli(["phase21-strikes", "--n-arena-seeds", "3"])
    assert rc == 0
    cli_p21 = json.loads(capsys.readouterr().out)
    assert cli_p21["ok"] is True


def test_phase22_track1_field_lift_m_m_obstruction_suite(capsys) -> None:
    res = verify_track1_field_lift_obstruction_suite(n_m6_samples=4096, seed=20261225)
    assert res["ok"] is True
    m4 = res["m4_M2F4"]
    assert m4["full_space_feasible"] is True and m4["full_space_plucker_rank"] == 35
    assert m4["exhaustive_mitm_proven_unsat_le"] == 8 and m4["exact_t_odd_star"] == 9
    assert m4["nonsym_9_10_witness"]["exact_all_minors_ok"] is True
    assert m4["nonsym_9_10_witness"]["is_non_symmetric"] is True
    assert m4["sym_9_10_witness"]["exact_all_minors_ok"] is True
    assert m4["sym_9_10_witness"]["n_symmetric_matrices"] == 9
    assert m4["all_65536_M4_odd_parity"] == 1.0
    assert m4["poly_compass"]["f2_affine_rank"] == 9

    m6 = res["m6_M2F8_dual_21_22"]
    assert m6["nonsym_dual_witness"]["exact_all_minors_ok"] is True
    assert m6["nonsym_dual_witness"]["is_trace_self_adjoint_all"] is False
    assert m6["sym_ref_witness"]["exact_all_minors_ok"] is True
    assert m6["sym_ref_witness"]["is_trace_self_adjoint_all"] is True
    assert m6["random_M6_odd_parity"] == 1.0
    assert m6["poly_compass"]["f2_affine_rank"] == 21
    assert m6["poly_compass"]["W4"] > 1.0

    frob = res["frob_linearized_rank_and_unsat_census"]
    assert frob["M6_M2F8_FULL_nonsym_FrobC6"]["plucker_rank"] == 39
    assert frob["M6_Sym3F4_FULL_FrobC6"]["plucker_rank"] == 36
    assert frob["M5_SymGab53_c1_FrobC5"]["plucker_rank"] == 23
    assert res["scaling_law_3_q_minus_1"]["breaks_sqrt_barrier"] is False

    # Phase-23 Full-2^25 M_5(F_2) symmetry census & exact A_5 15/16 pentagon witness
    m5c = res["phase23_m5_full_symmetry_and_mixed_rank_census"]
    assert m5c["ok"] is True
    p15 = m5c["m5_a5_pentagon_15_16_exact_witness"]
    assert p15["verification"]["exact_all_minors_ok"] is True
    assert p15["verification"]["n_nonzero"] == 15
    assert p15["a5_invariant_60_perms"] is True
    assert p15["c5_orbit_decomposition"] == [1, 1, 1, 1, 1, 5, 5]
    assert p15["random_M5_odd_parity"] == 1.0
    assert m5c["nonsym_alt5_3coset_s2s2_trans"]["plucker_rank"] == 44
    assert m5c["m4_stella_permutation_stabilizer_diagnosis"]["aut_s4_order"] == 1
    assert m5c["m4_stella_permutation_stabilizer_diagnosis"]["f2_span_size"] == 32

    # Phase-24 Mountain-2 Universal All-2n Exterior Contraction & Zero-Z3 Alt_8 Phi Law
    ext = res["phase24_all2n_exterior_phi_rigidity"]
    assert ext["ok"] is True
    c_map = ext["universal_all_2n_contraction_R2n_in_span"]
    assert c_map["Alt_6"]["exact"] is True and c_map["Alt_6"]["identically_zero"] is True
    assert c_map["Alt_8"]["exact"] is True
    assert c_map["Alt_10"]["exact"] is True
    assert c_map["Alt_12"]["exact"] is True
    a8p = ext["alt8_zero_z3_pure_algebra_phi_theorem"]
    assert a8p["exact_hits"] == a8p["total_tested"] and a8p["total_tested"] >= 99
    assert a8p["eliminates_all_19_z3_sp8_calls"] is True

    # Phase-25 Vector-3 Universal All-(2n >= 10) Exterior Wedge-Q4 + Rank(*L_{2n-2}) Law
    g10 = res["phase25_all2n_ge10_wedge_and_rank_rigidity"]
    assert g10["ok"] is True
    v8b = g10["v8_exhaustive_192_block_reduction"]
    assert v8b["symp_rk4"]["v8_to_v10_block_exact"] == 64 and v8b["symp_rk4"]["phi1_starL6_ranks"] == [6, 8]
    assert v8b["mix_rk2"]["v8_to_v10_block_exact"] == 64 and v8b["mix_rk2"]["phi1_starL6_ranks"] == [6]
    assert v8b["iso_rk0"]["v8_to_v10_block_exact"] == 64 and v8b["iso_rk0"]["phi1_starL6_ranks"] == []
    assert g10["alt10_sp10_all_162_rcf"]["exact_hits"] == 162
    assert g10["alt10_sp10_all_162_rcf"]["r10_eq_c3A_xor_c2B_32_companions"] == 32
    assert g10["alt10_general_and_singular"]["random_nonbipartite_exact"] == 30
    assert g10["alt10_general_and_singular"]["adversarial_singular_exact"] == 16
    assert g10["alt12_m6_and_general"]["exact_hits"] == g10["alt12_m6_and_general"]["total"]

    # CLI smoke test for `field-lift-audit`
    rc = run_cli(["field-lift-audit", "--n-m6-samples", "2048"])
    assert rc == 0
    cli_fl = json.loads(capsys.readouterr().out)
    assert cli_fl["ok"] is True


def test_unified_boundary_law_all_five_laws_and_ed25519_seal(tmp_path: Path, capsys) -> None:
    priv, pub = generate_ed25519_keypair()
    _, wrong_pub = generate_ed25519_keypair()
    out_holo = tmp_path / "unified_boundary_law_v5_signed.holo"
    sealed = seal_boundary_law_proof_cartridge(
        out_holo,
        privkey_pem=priv,
        pubkey_pem=pub,
        run_lean=True,
        n_mc=30,
        n_f7_samples=200_000,
    )
    assert sealed["ok"] is True
    assert sealed["signature_verified"] is True
    assert sealed["proof_bundle_verified"] is True
    assert sealed["lean_verified"] is True
    assert sealed["lean_executed"] is True
    assert sealed["proof_bundle"]["proof_id"] == "UnifiedBoundaryLawV5.all_100_theorems"
    assert out_holo.exists()

    laws = sealed["audit"]["laws"]
    assert laws["law1_parity_quadrature_obstruction"]["ok"] is True
    assert laws["law2_four_point_taxonomy_and_plucker"]["ok"] is True
    assert laws["law3_closure_extremality_and_catalytic_duality"]["ok"] is True
    assert laws["law3_closure_extremality_and_catalytic_duality"]["catos_v436_sym5_alt6_bridge"]["ok"] is True
    assert laws["law3_closure_extremality_and_catalytic_duality"]["catos_v437_bipartite_and_cook_mertz_e4_bridge"]["ok"] is True
    assert laws["law3_closure_extremality_and_catalytic_duality"]["cook_mertz_f7_quartic_e5_and_height2"]["ok"] is True
    assert laws["law3_closure_extremality_and_catalytic_duality"]["three_layer_support_normalized_compass"]["ok"] is True
    assert laws["law3_closure_extremality_and_catalytic_duality"]["phase21_three_strike_suite"]["ok"] is True
    assert laws["law3_closure_extremality_and_catalytic_duality"]["phase22_track1_field_lift_obstruction"]["ok"] is True
    assert laws["law4_entropy_primacy_and_noncollapsing_height"]["ok"] is True
    assert laws["law5_cat0_nonassociativity_and_barycenter"]["ok"] is True
    assert sealed["audit"]["c_wall_0_to_4_crossed"] is False

    # Fail-closed loader check: succeeds with right key, fails with wrong key or wrong source SHA
    loaded = load_and_verify_boundary_law_cartridge(out_holo, pub)
    assert loaded["ok"] is True and loaded["n_lean_theorems"] == 100
    assert loaded["n_axiom_reports"] == 100
    assert loaded["lean_executed"] is True and loaded["lean_verified"] is True
    assert loaded["n_controls_passed"] == 11
    assert "boundary_law.catos_v437_alt8_codes" in loaded["witness_tensor_shapes"]
    with pytest.raises(ValueError):
        load_and_verify_boundary_law_cartridge(out_holo, wrong_pub)
    with pytest.raises(HoloIntegrityError, match="source_sha256 mismatch"):
        load_and_verify_boundary_law_cartridge(out_holo, pub, expected_lean_source_sha256="0" * 64)

    # CLI test runs mandatory live Lean 4.37.1 verification + Ed25519 seal
    cli_out = tmp_path / "cli_boundary_law_signed.holo"
    rc = run_cli(["boundary-law", "--n-mc", "25", "--seal-out", str(cli_out)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["signature_verified"] is True
    assert payload["proof_bundle_verified"] is True
    assert payload["lean_verified"] is True
    assert payload["lean_executed"] is True


def test_eigenbuddy_runtime_v5_boundary_law_gate_and_zero_torch(tmp_path: Path) -> None:
    # 1. Verify EigenBuddyRuntimeV5 imports zero PyTorch in a clean subprocess
    lab_root = Path(__file__).resolve().parents[3]
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; from EIGEN_HOLO.eigen_buddy.core import EigenBuddyRuntimeV5; "
            "assert 'torch' not in sys.modules, 'torch leaked!'; print('ZERO_TORCH_OK')",
        ],
        env={"PYTHONPATH": str(lab_root)},
        capture_output=True,
        text=True,
        check=False,
        timeout=30.0,
    )
    assert proc.returncode == 0 and "ZERO_TORCH_OK" in proc.stdout

    # 2. Runtime must fail closed before a verified Track-3 cartridge is loaded
    rt = EigenBuddyRuntimeV5(tmp_path / "rt_ws")
    pre = rt.gate_action_by_boundary_law("merge_consolidation_check", {"k_specialists": 3, "merge_mode": "cat0_barycenter"})
    assert pre["allowed"] is False and pre["law"] == "PRECONDITION"
    with pytest.raises(ValueError):
        rt.consolidate_cat0_certified(np.zeros((8, 8), dtype=np.float32), [np.ones((8, 8), dtype=np.float32)] * 3)

    # 3. Seal & load verified Ed25519 cartridge into runtime with mandatory live Lean 4.37.1
    sealed_rt = rt.seal_boundary_law_cartridge(run_lean=True, n_mc=20, n_f7_samples=200_000)
    assert sealed_rt["ok"] is True
    assert sealed_rt["cert"]["n_lean_theorems"] == 100
    assert sealed_rt["cert"]["lean_executed"] is True
    assert sealed_rt["cert"]["lean_verified"] is True

    # 4. Enforce all 5 certified Boundary-Crossing Laws + quantitative 3-layer support-hole gate
    assert rt.gate_action_by_boundary_law("readout_parity_check", {"requires_odd_phase": True, "channel_is_even_only": True})["allowed"] is False
    assert rt.gate_action_by_boundary_law("readout_parity_check", {"requires_odd_phase": True, "channel_is_even_only": False})["allowed"] is True

    assert rt.gate_action_by_boundary_law("symmetry_metric_check", {"is_2_transitive": True, "witness_is_metric_only": True})["allowed"] is False
    assert rt.gate_action_by_boundary_law("symmetry_metric_check", {"is_2_transitive": True, "witness_is_metric_only": False})["allowed"] is True

    assert rt.gate_action_by_boundary_law("closure_synergy_check", {"parity_matched_Q1_checked": False})["allowed"] is False
    assert rt.gate_action_by_boundary_law("closure_synergy_check", {"parity_matched_Q1_checked": True, "G_geom_bits": -0.05})["allowed"] is False
    assert rt.gate_action_by_boundary_law("closure_synergy_check", {"parity_matched_Q1_checked": True, "G_geom_bits": 0.5, "requires_higher_order_Ek": True, "is_factored_monomial": True})["allowed"] is False
    # Quantitative support-hole G_geom spoofing caught WITHOUT boolean flag!
    hole_dec = rt.gate_action_by_boundary_law(
        "closure_synergy_check",
        {"parity_matched_Q1_checked": True, "G_geom_bits": 1.29, "requires_higher_order_Ek": True, "support_coverage_rho": 0.118, "E_top_bits": 0.0},
    )
    assert hole_dec["allowed"] is False and hole_dec["law"] == "LAW_III_SUPPORT_HOLE_INFLATION"
    # Quantitative 2-body / 1-bit LSB collapse caught!
    e2_dec = rt.gate_action_by_boundary_law(
        "closure_synergy_check",
        {"parity_matched_Q1_checked": True, "G_geom_bits": 0.01, "requires_higher_order_Ek": True, "E2_fraction": 1.0},
    )
    assert e2_dec["allowed"] is False and e2_dec["law"] == "LAW_III_THREE_LAYER_FILTER"
    assert rt.gate_action_by_boundary_law(
        "closure_synergy_check",
        {"parity_matched_Q1_checked": True, "G_geom_bits": 0.598, "requires_higher_order_Ek": True, "support_coverage_rho": 0.993, "E2_fraction": 0.002, "E_top_bits": 0.303, "C_top": 0.299},
    )["allowed"] is True

    assert rt.gate_action_by_boundary_law("height_channel_check", {"has_entropy_channel": True, "has_height_channel": False})["allowed"] is False
    assert rt.gate_action_by_boundary_law("height_channel_check", {"has_entropy_channel": True, "has_height_channel": True})["allowed"] is True

    assert rt.gate_action_by_boundary_law("merge_consolidation_check", {"k_specialists": 3, "merge_mode": "sequential"})["allowed"] is False
    assert rt.gate_action_by_boundary_law("merge_consolidation_check", {"k_specialists": 3, "merge_mode": "cat0_barycenter"})["allowed"] is True

    # 5. Live certified 3-way CAT(0) specialist consolidation passes end-to-end
    rng = np.random.default_rng(20261225)
    w0 = rng.normal(0.0, 0.2, size=(16, 16)).astype(np.float32)
    specs = [w0 + rng.normal(0.0, 0.1, size=(16, 16)).astype(np.float32) for _ in range(3)]
    merged, meta = rt.consolidate_cat0_certified(w0, specs)
    assert merged.shape == (16, 16)
    assert meta["boundary_law_gate"]["allowed"] is True
    assert meta["boundary_law_gate"]["proof_id"] == "UnifiedBoundaryLawV5.all_100_theorems"

    # 6. Top-shell proportional & Gate-then-Barycenter CAT(0) zero huge adversarial decoy with EXACT zero drift!
    huge_decoy = w0 + 1000.0 * np.ones((16, 16), dtype=np.float32)
    merged_clean, _ = rt.consolidate_cat0_top_shell_weighted(
        w0, specs, top_shell_scores=[0.195, 0.299, 0.051], save_name="clean_top_shell.holo"
    )
    merged_with_decoy, meta_dec = rt.consolidate_cat0_top_shell_weighted(
        w0,
        specs + [huge_decoy],
        top_shell_scores=[0.195, 0.299, 0.051, 0.0],
        save_name="decoy_top_shell.holo",
    )
    assert meta_dec["top_shell_weighting"]["n_decoys_zeroed"] == 1
    assert meta_dec["top_shell_weighting"]["weights"][3] == 0.0
    assert float(np.max(np.abs(merged_with_decoy - merged_clean))) <= 1e-6

    # 7. Gate-then-Barycenter achieves BOTH exact 0 decoy drift AND exact 1.0 Cauchy-Schwarz factor (= clean uniform!)
    gtb_merged, meta_gtb = rt.consolidate_cat0_gate_then_barycenter(
        w0,
        specs + [huge_decoy],
        gate_scores=[0.051, 0.299, 0.195, 0.0],
        save_name="decoy_gtb.holo",
    )
    assert meta_gtb["gate_then_barycenter"]["n_survivors"] == 3
    assert meta_gtb["gate_then_barycenter"]["n_decoys_zeroed"] == 1
    assert meta_gtb["gate_then_barycenter"]["cauchy_schwarz_variance_factor"] == 1.0
    assert float(np.max(np.abs(gtb_merged - merged))) <= 1e-5

    # 8. Runtime literal weight compilation & .holo v5 adapter-bank packing work with zero PyTorch!
    lit_rt = rt.compile_literal_weights(mod_p=7, parity_bits=4, kv_dim=16)
    assert lit_rt["ok"] is True and lit_rt["grad_steps"] == 0
    pack_res = rt.pack_specialists(
        {
            f"spec_{i}": (
                rng.normal(0.0, 0.2, size=(16, 2)).astype(np.float32),
                rng.normal(0.0, 0.2, size=(2, 16)).astype(np.float32),
            )
            for i in range(4)
        },
        rank=2,
    )
    assert pack_res["n_skills"] == 4
    fl_rt = rt.audit_track1_field_lifts(n_m6_samples=2048)
    assert fl_rt["ok"] is True and fl_rt["m4_M2F4"]["exact_t_odd_star"] == 9


def test_phase24_qemu_appliance_mmu_pf_ed25519_q16_and_s5_zero_torch(tmp_path: Path) -> None:
    """Zero-PyTorch bare-metal QEMU appliance test: RFC-8032 Ed25519 + x86 IDT #PF + Q16-RevGRU + S_5."""
    if not qemu_toolchain_available():
        pytest.skip("QEMU bare-metal toolchain unavailable")
    import hashlib
    import struct
    from cryptography.hazmat.primitives import serialization

    priv_pem, _pub_pem = generate_ed25519_keypair()
    priv = serialization.load_pem_private_key(priv_pem, password=None)
    raw_pub32 = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )

    # Compact synthetic RQ16 blob (n_vocab=10, d_half=8, hid=16, n_classes=4, shift=1) - zero PyTorch!
    rng = np.random.default_rng(24042)
    n_vocab, d_half, hid, n_classes, shift = 10, 8, 16, 4, 1
    dtot = 2 * d_half
    n_i32 = (
        hid * d_half + n_vocab * hid + d_half * hid + d_half + d_half * hid + d_half
        + hid * d_half + n_vocab * hid + d_half * hid + d_half + d_half * hid + d_half
        + n_classes * dtot + n_classes
    )
    weights_i32 = rng.integers(-8000, 8000, size=(n_i32,), dtype=np.int32)
    rq16_blob = struct.pack("<4sIIIIII", b"RQ16", 1, n_vocab, d_half, hid, n_classes, shift) + weights_i32.astype("<i4").tobytes()
    w_sha32 = hashlib.sha256(rq16_blob).digest()
    sig64 = priv.sign(w_sha32)
    ed25_blob = b"ED25" + raw_pub32 + sig64 + w_sha32
    dirty_tape = rng.integers(0, 256, size=(4096,), dtype=np.uint8)

    holo_p = tmp_path / "phase24_appliance_signed.holo"
    drv = HoloDriveV5.create(holo_p, tenant_id=24, note="Phase-24 appliance unit test")
    try:
        drv.put_tensor("dirty_tape_4k", dirty_tape, compress=False, alignment=ALIGN_4K)
        drv.put_tensor("rq16_weights", np.frombuffer(rq16_blob, dtype=np.uint8).copy(), compress=False, alignment=ALIGN_4K)
        drv.put_tensor("ed25519_env", np.frombuffer(ed25_blob, dtype=np.uint8).copy(), compress=False, alignment=ALIGN_4K)
        drv.commit(note="pack synthetic RQ16 + ED25 + 4K dirty tape")
    finally:
        drv.close()

    wrong_pk = bytearray(raw_pub32)
    wrong_pk[0] ^= 1
    tok_str = "".join(str(int(x)) for x in rng.integers(0, 10, size=(256,)))
    res = run_qemu_appliance_rpc(
        holo_p,
        commands=[
            f"VERIFY_ED25519_PK {raw_pub32.hex()}",
            f"VERIFY_ED25519_PK {wrong_pk.hex()}",
            "FAULT_WRITE_RO",
            "BASELINE_SNAP_CLIFF 32 128",
            "BASELINE_SNAP_CLIFF 33 128",
            f"LOAD_TOKENS {tok_str}",
            "BUDDY_Q16_RUN 0 0",
            "BUDDY_Q16_RUN 1 0",
            "S5_PINGPONG_CAT 32 32 0",
            "NEOBUS_Z64_CAT 25001 0",
            "CATOS_B3_SWAR 7 5 0",
            "DELTA3_CUBIC_CAT 13 0",
            "BUDDY_Q16_RUN 1 1",
            "S5_PINGPONG_CAT 32 32 1",
            "NEOBUS_Z64_CAT 25001 1",
            "CATOS_B3_SWAR 7 5 1",
            "DELTA3_CUBIC_CAT 13 1",
        ],
    )
    assert res["ok"] is True
    assert res["kernel_banned_simd_avx_insns"] == 0
    boot = res["boot"]
    assert boot["cr0_pg"] == 1 and boot["cr0_wp"] == 1
    assert boot["ed25519_checked"] is True and boot["ed25519_ok"] is True
    assert boot["ro_pages"] >= 3 and boot["rw_tape_pages"] == 1

    (
        r_pk_ok, r_pk_bad, r_pf_ro, r_s32, r_s33, _r_ld,
        r_b0, r_b1, r_s5, r_z64, r_b3, r_d3,
        r_bkill, r_s5kill, r_z64kill, r_b3kill, r_d3kill, _r_q,
    ) = res["responses"]
    assert r_pk_ok["ok"] is True and r_pk_bad["ok"] is False and r_pk_bad["rc"] == -12
    assert r_pf_ro["hw_page_fault"] is True and r_pf_ro["err_code"] == 3 and r_pf_ro["cr2"] == r_pf_ro["target_addr"]
    assert r_s32["ok"] is True and r_s32["hw_page_fault"] is False
    assert r_s33["ok"] is False and r_s33["hw_page_fault"] is True and r_s33["err_code"] == 2 and r_s33["cr2"] == r_s33["guard_addr"]
    assert r_b0["ok"] is True and r_b0["max_state_err"] == 0 and r_b0["pre_sha256"] == r_b0["post_sha256"]
    assert r_b1["ok"] is True and r_b1["max_state_err"] == 0 and r_b1["pre_sha256"] == r_b1["post_sha256"]
    assert r_s5["ok"] is True and r_s5["pre_sha256"] == r_s5["post_sha256"]
    assert r_z64["ok"] is True and r_z64["max_diff_nonzero"] == 0 and r_z64["backup_bytes"] == 0 and r_z64["pre_sha256"] == r_z64["post_sha256"]
    assert r_b3["ok"] is True and r_b3["exhaustive_restore_errs"] == 0 and r_b3["exhaustive_monomial_errs"] == 0 and r_b3["swar_evals"] == 5440 and r_b3["swar_cubic_errs"] == 0 and r_b3["pre_sha256"] == r_b3["post_sha256"]
    assert r_d3["ok"] is True and r_d3["cubic_exact_words"] == 512 and r_d3["deg4_leaked_words"] == 512 and r_d3["sample_cubic_lo32"] == 6 * (13 ** 3) and r_d3["pre_sha256"] == r_d3["post_sha256"]
    assert r_bkill["ok"] is False and r_bkill["rc"] == -12 and r_bkill["pre_sha256"] != r_bkill["post_sha256"]
    assert r_s5kill["ok"] is False and r_s5kill["rc"] == -12 and r_s5kill["pre_sha256"] != r_s5kill["post_sha256"]
    assert r_z64kill["ok"] is False and r_z64kill["rc"] == -12 and r_z64kill["pre_sha256"] != r_z64kill["post_sha256"]
    assert r_b3kill["ok"] is False and r_b3kill["rc"] == -12 and r_b3kill["pre_sha256"] != r_b3kill["post_sha256"]
    assert r_d3kill["ok"] is False and r_d3kill["rc"] == -12 and r_d3kill["pre_sha256"] != r_d3kill["post_sha256"]

    # Zero-PyTorch generic RQ16 v2 + ED25 cartridge adapter check (for CatChat tools/neo_bus!)
    n_i32_v2 = (
        hid * d_half + n_vocab * hid + n_vocab * hid + hid + d_half * hid + d_half + d_half * hid + d_half
        + hid * d_half + n_vocab * hid + n_vocab * hid + hid + d_half * hid + d_half + d_half * hid + d_half
        + n_classes * dtot + n_classes
    )
    w_v2 = rng.integers(-6000, 6000, size=(n_i32_v2,), dtype=np.int32)
    rq16_v2 = struct.pack("<4sIIIIII", b"RQ16", 2, n_vocab, d_half, hid, n_classes, 1) + w_v2.astype("<i4").tobytes()
    holo_v2 = tmp_path / "generic_rq16_v2_signed.holo"
    ginfo = pack_generic_rq16_ed25_cartridge(rq16_v2, holo_v2, priv_pem, dirty_tape_bytes=dirty_tape.tobytes())
    assert ginfo["ok"] is True
    vres = run_qemu_appliance_rpc(holo_v2, commands=[f"LOAD_TOKENS {tok_str}", "BUDDY_Q16_RUN 0 0", "BUDDY_Q16_RUN 1 0"])
    assert vres["ok"] is True and vres["boot"]["ed25519_ok"] is True
    assert vres["responses"][1]["ok"] is True and vres["responses"][2]["ok"] is True and vres["responses"][2]["max_state_err"] == 0

    # Forged-SHA 1-bit signature tamper MUST be caught exclusively by bare-metal Ed25519!
    raw = bytearray(holo_p.read_bytes())
    ed_off = raw.find(b"ED25")
    assert ed_off > 64
    raw[ed_off + 36] ^= 1
    raw[ed_off - 40 : ed_off - 8] = hashlib.sha256(bytes(raw[ed_off : ed_off + 132])).digest()
    tamper_p = tmp_path / "tamper_sig.holo"
    tamper_p.write_bytes(bytes(raw))
    tres = run_qemu_appliance_rpc(tamper_p, commands=["QUIT"])
    assert tres["ok"] is False and tres["boot"]["ed25519_ok"] is False and tres["boot"]["rc"] == -12
