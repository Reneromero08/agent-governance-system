"""test_holo_v5_compass_gap_closure.py - Strict -W error tests for Phase 31
Compass Gap-Closure Suite (ZERO PyTorch, ZERO SciPy, 7-bit ASCII):
  1. Gap 1: True ZERO-LABEL bare-metal QEMU intrinsic conservation self-healing
     (`COMPASS_DREAM_SELF_HEAL`, ZERO `LOAD_OBS`, rule_id=1/2/3 negative control).
  2. Gap 2: `COMPASS-20261226033239` Promise-Aware Direct Row Bisection (`<=6` / `<=9`
     post-grid queries on 1-deletion) vs 2-deletion parity evasion & Covering Gate.
  3. Gap 3: Minimal Seed-Anchor Phase Transition closing real frozen `kauri-CB`
     with `k=32` (`4x` fewer than 128 -> `116/256`, beating 128-anchor 96 & 101!).
  4. Gap 4: `COMPASS-20261226033933` FP64->FP32 Q16 shear interchange bug closure
     (pre-flight predictor 100% recall + lossless `.holo` v5 vault) &
     `PRIMONSWARM-20261226034950` 3-way resolution-vs-contradiction Compass gate.
  5. Gap 5: `CATOS-20261226033513` live 512-vq `HyperbolicHoloConstellationV5`
     with physical disk shard `unlink()` + pure-NumPy Uhlmann fidelity + 1,024-bit
     zero-bond-growth Weyl-Heisenberg bank + reusable wormhole double-commutator,
     plus `holo compass-close-gaps` CLI & `EigenBuddyRuntimeV5` facade checks.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from EIGEN_HOLO.eigen_buddy.core import EigenBuddyRuntimeV5
from EIGEN_HOLO.holo.container import (
    DECISION_ABSTAIN_INSUFFICIENT_RESOLUTION,
    DECISION_ACCEPT_LAW,
    DECISION_REJECT_CONTRADICTION,
    classify_law_resolution_vs_contradiction,
    intrinsic_law_legal_py,
    qemu_toolchain_available,
    run_hyperbolic_512vq_constellation_and_weyl_bank_audit,
    run_kinetic_promise_vs_multideletion_audit,
    run_phase31_gap_closure_suite,
    run_precision_interchange_and_resolution_gate_audit,
    run_seeded_kauri_cb_phase_transition_audit,
    run_zero_label_qemu_self_heal_audit,
    seal_lossless_reversible_vault_v5,
)
from EIGEN_HOLO.holo.container.cli import run_cli


def test_phase31_gap1_zero_label_qemu_self_heal_and_negative_control(tmp_path: Path) -> None:
    # Direct unit checks of exact intrinsic conservation laws (rule_id=1 lexer, 2 mod, 3 all-violate)
    assert intrinsic_law_legal_py(1, 0, 0, 0) is True
    assert intrinsic_law_legal_py(1, 0, 0, 1) is False
    assert intrinsic_law_legal_py(1, 1, 0, 1) is True
    assert intrinsic_law_legal_py(1, 9, 3, 3) is False
    assert intrinsic_law_legal_py(1, 9, 3, 0) is True
    assert intrinsic_law_legal_py(2, 3, 1, 3) is True
    assert intrinsic_law_legal_py(2, 3, 1, 2) is False
    assert intrinsic_law_legal_py(3, 0, 0, 0) is False

    if not qemu_toolchain_available():
        pytest.skip("QEMU bare-metal toolchain unavailable")

    res = run_zero_label_qemu_self_heal_audit(tmp_path / "g1_qemu")
    assert res["ok"] is True
    assert res["kernel_banned_simd_avx_insns"] == 0
    assert res["zero_external_labels_sent"] is True
    m3 = res["m3_zero_label_self_heal"]
    assert m3["exact_0bit_parity"] is True
    assert m3["causal_act_lift"] > 0
    assert m3["self_healed_act_count"] > m3["raw_act_count"]
    assert m3["pruned_worlds_count"] == 1
    assert m3["final_alive_mask"] == 3
    assert m3["total_law_violations"][0] == 0
    assert m3["total_law_violations"][1] == 0
    assert m3["total_law_violations"][2] > 0
    assert m3["pre_eq_post"] is True
    assert m3["skip_uncompute_rc"] == -12

    nc = res["all_violated_negative_control"]
    assert nc["exact_0bit_parity"] is True
    assert nc["pruned_worlds_count"] == 0
    assert nc["self_healed_commits"] == 0
    assert nc["all_violated_conflict_events"] > 0
    assert nc["final_alive_mask"] == 7


def test_phase31_gap2_kinetic_promise_row_bisection_vs_multideletion() -> None:
    res = run_kinetic_promise_vs_multideletion_audit()
    assert res["ok"] is True
    cases = res["cases"]
    assert cases["det4_1del_diag"]["promise_row_bisection"]["post_grid_queries"] <= 6
    assert cases["det4_1del_diag"]["promise_row_bisection"]["exact"] == 36
    assert cases["det5_1del_diag"]["promise_row_bisection"]["post_grid_queries"] <= 9
    assert cases["det5_1del_diag"]["promise_row_bisection"]["exact"] == 100

    # Two deletions defeat the 1-deletion all-ones parity detector (`detected=False`, hallucinations > 0)
    assert cases["det4_2del_disjoint"]["promise_row_bisection"]["detected"] is False
    assert cases["det4_2del_disjoint"]["promise_row_bisection"]["hallucinations"] > 0
    assert cases["det4_2del_canceling_sq"]["promise_row_bisection"]["detected"] is False
    assert cases["det5_2del_disjoint"]["promise_row_bisection"]["detected"] is False

    # Covering Multi-Deletion Gate achieves 100% exact recovery with 0 hallucinations across ALL 7 cases
    for cname, rec in cases.items():
        cov = rec["covering_multideletion_gate"]
        assert cov["exact"] == rec["total_squares"], f"Mismatch on {cname}: {cov}"
        assert cov["hallucinations"] == 0, f"Hallucination on {cname}: {cov}"


def test_phase31_gap3_seeded_kauri_cb_phase_transition_closure() -> None:
    # Fast seed_ks=(8, 32, 48) exercises full sub-threshold -> crossing -> saturation curve on real kauri-CB!
    res = run_seeded_kauri_cb_phase_transition_audit(include_real_kauri=True, seed_ks=(8, 32, 48))
    assert res["ok"] is True
    syn = res["synthetic_anisotropic_seed_curve"]
    assert syn[-1]["unpaired_acc_pct"] >= 75.0
    assert syn[-1]["unpaired_exact"] > syn[0]["unpaired_exact"]

    real = res["real_kauri_CB"]
    if real["available"]:
        by_k = {r["k_seed"]: r for r in real["kauri_CB_seed_curve"]}
        assert by_k[8]["e2e_256_correct"] < 60
        assert by_k[32]["unpaired_acc_pct"] >= 60.0
        assert by_k[32]["e2e_256_correct"] > 101
        assert by_k[32]["beats_128_anchor_compass_96"] is True
        assert by_k[32]["beats_128_anchor_best_alt_101"] is True
        assert by_k[48]["e2e_256_correct"] >= 125


def test_phase31_gap4_precision_interchange_vault_and_resolution_gate(tmp_path: Path) -> None:
    res = run_precision_interchange_and_resolution_gate_audit(tmp_path / "g4_prec")
    assert res["ok"] is True

    sh = res["q16_shear_interchange"]
    assert sh["sender_fp64_self_errors"] == 0
    assert sh["receiver_fp32_self_errors"] == 0
    assert sh["cross_gen_fp32_failures"] > 0
    assert sh["crossed_check_equivalence_exact"] is True
    assert sh["preflight_missed_failures"] == 0
    assert sh["preflight_recall"] == 1.0
    assert sh["lossy_fp32_promotion_rejected"] is True
    assert sh["lossless_v5_vault_failures"] == 0

    pg = res["primon_resolution_vs_contradiction_gate"]
    assert pg["fp64_valid_accepted"] == 33
    assert pg["fp64_alt_rejected"] == 167
    assert pg["fp32_naive_false_rejections_of_valid_laws"] >= 20
    assert pg["fp32_compass_false_rejections"] == 0
    assert pg["fp32_compass_abstain_insufficient_resolution"] > 0
    assert pg["fp32_compass_alt_rejected"] == 167

    # Direct unit test of 3-way resolution gate & fail-closed vault sealer
    assert classify_law_resolution_vs_contradiction(1e-12, 1e-9, 2e-5) == DECISION_ACCEPT_LAW
    assert classify_law_resolution_vs_contradiction(5e-6, 1e-9, 2e-5) == DECISION_ABSTAIN_INSUFFICIENT_RESOLUTION
    assert classify_law_resolution_vs_contradiction(1e-2, 1e-9, 2e-5) == DECISION_REJECT_CONTRADICTION
    with pytest.raises(ValueError):
        seal_lossless_reversible_vault_v5(
            tmp_path / "reject_f32.holo",
            {"w": np.ones((4, 4), dtype=np.float32)},
        )


def test_phase31_gap5_hyperbolic_512vq_constellation_cli_and_runtime(tmp_path: Path, capsys) -> None:
    g5 = run_hyperbolic_512vq_constellation_and_weyl_bank_audit(tmp_path / "g5_hyp")
    assert g5["ok"] is True
    assert g5["constellation"]["virtual_qubits"] == 512
    assert g5["constellation"]["physical_holo_shards"] == 17
    assert g5["constellation"]["total_tensors_sealed"] == 127
    assert len(g5["constellation"]["root_super_root_sha256"]) == 64

    w = g5["weyl_1024bit_zero_bond_growth"]
    assert w["symplectic_bits"] == 1024
    assert w["internal_bond_growth"] == 0
    assert w["max_global_phase_err"] < 1e-12
    assert w["max_tensor_restore_err"] < 1e-13

    er = g5["physical_disk_shard_deletion_uhlmann"]
    assert len(er) == 3
    assert er[0]["deleted_on_disk_confirmed"] is True and er[0]["exact_uhlmann_recovery_fidelity"] > 0.995
    assert er[1]["deleted_on_disk_confirmed"] is True and er[1]["exact_uhlmann_recovery_fidelity"] > 0.985
    assert er[2]["deleted_on_disk_confirmed"] is True and er[2]["exact_uhlmann_recovery_fidelity"] > 0.93

    wh = g5["reusable_wormhole_double_commutator"]
    assert len(wh) == 2
    for rec in wh:
        assert rec["qubits_crossing"] == 0
        assert rec["max_phase_err"] < 1e-12
        assert rec["max_throat_restore_err"] < 1e-13

    # CLI (`holo compass-close-gaps --no-kauri`) & EigenBuddyRuntimeV5 facade end-to-end check
    if qemu_toolchain_available():
        rc = run_cli(["compass-close-gaps", "--no-kauri", "--tmp-dir", str(tmp_path / "cli_g31")])
        assert rc == 0
        cli_out = json.loads(capsys.readouterr().out)
        assert cli_out["ok"] is True

        rt = EigenBuddyRuntimeV5(tmp_path / "rt_g31")
        rt_res = rt.run_compass_gap_closure_suite(include_kauri=False)
        assert rt_res["ok"] is True
        vseal = rt.seal_lossless_reversible_vault({"w1": np.eye(4, dtype=np.float64)})
        assert vseal["ok"] is True
        assert rt.classify_resolution_vs_contradiction(1e-6, 1e-9, 2e-5) == DECISION_ABSTAIN_INSUFFICIENT_RESOLUTION
    else:
        res_nok = run_phase31_gap_closure_suite(tmp_path / "suite_nok", include_kauri=False)
        assert res_nok["gap2_kinetic_promise_vs_multideletion"]["ok"] is True
        assert res_nok["gap4_precision_interchange_and_resolution_gate"]["ok"] is True
        assert res_nok["gap5_hyperbolic_512vq_constellation_weyl"]["ok"] is True
