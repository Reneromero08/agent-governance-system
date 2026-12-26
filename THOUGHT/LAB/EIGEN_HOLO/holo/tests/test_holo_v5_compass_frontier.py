"""test_holo_v5_compass_frontier.py - Strict -W error tests for Phase 28 Compass Frontier
(ZERO PyTorch):
  1. Pillar 2: Bare-metal QEMU autonomous multi-turn `COMPASS_SESSION` (`CPSC` + `ED25` + 4K tape)
     with 0-bit parity, adaptive branching, dynamic Anti-Mode-Collapse rival spawning, conflict
     absorption, hardware `#PF`, `SKIP_UNCOMPUTE -> rc=-12`, and forged-SHA tamper kill.
  2. Pillar 3: Kauri zero-label auto-OOF bridge (`387/512`, CB=`148/256`, DA=`239/256`),
     4-bit Mahalanobis open-set intruder falsification, and unseen 3rd-encoder nonlinear holdout.
  3. Pillar 4A: Breaking the Depth-2 wall via gauge-invariant partition refinement & operand
     promotion (strict Depth 3 on `d=4` & Depth 4 on `d=5`) + causal knockout/ablation controls.
  4. Pillar 4B: Q34 coherent reference inversion breaking (`1,392` maps, `696` J-orbits, `256`
     symmetric consequences -> `0/696` vs 1-trial asymmetric -> `696/696`) + `EigenBuddyRuntimeV5`
     zero-PyTorch wiring check.
"""
from __future__ import annotations

import sys
from pathlib import Path

from EIGEN_HOLO.eigen_buddy.core import EigenBuddyRuntimeV5
from EIGEN_HOLO.holo.container import (
    run_bare_metal_qemu_compass_session_audit,
    run_depth3_autonomous_invention_audit,
    run_kauri_auto_oof_and_openset_audit,
    run_q34_consequence_inversion_audit,
)


def test_phase28_pillar2_bare_metal_qemu_multi_turn_compass_session(tmp_path: Path) -> None:
    res = run_bare_metal_qemu_compass_session_audit(tmp_path / "qemu_cpsc")
    assert res["ok"] is True
    if not res.get("qemu_skipped", False):
        assert res["kernel_banned_simd_avx_insns"] == 0
        assert res["zero_bit_exact_parity_all_5_sessions"] is True
        assert res["adaptive_branching_verified"] is True
        assert res["dynamic_rival_spawning_verified"] is True
        assert res["conflict_absorption_verified"] is True
        assert res["hw_pf_and_tamper_kills_verified"] is True
        sc = res["scenarios"]
        assert sc["branch_left_act0"]["final_chosen_action"] == 0
        assert sc["branch_right_a_act1"]["final_chosen_action"] == 1
        assert sc["branch_right_b_act2"]["final_chosen_action"] == 2
        assert sc["singleton_dynamic_rival_spawn"]["spawned_rivals_total"] >= 1
        assert sc["conflict_abstain"]["final_decision"] == 3
        assert sc["hw_pf_err_code"] == 3
        assert sc["kill_skip_uncompute_rc"] == -12
        assert sc["tamper_ed25519_ok"] is False
        assert sc["tamper_session_rc"] == -12


def test_phase28_pillar3_kauri_auto_oof_and_openset_falsification() -> None:
    res = run_kauri_auto_oof_and_openset_audit(include_controls=True)
    assert res["ok"] is True
    synth = res["synthetic_3rd_encoder"]
    assert synth["adaptive_correct_128"] >= 100
    assert synth["causal_feedback_gain"] >= 10
    assert synth["open_set_falsification"]["auroc"] >= 0.88
    if res["archived_banks_present"]:
        assert res["zero_receiver_labels"] is True
        tot = res["totals_512"]
        assert tot["phase28_auto_oof_adaptive"] >= 380
        assert tot["gain_vs_kauri_md_best_alt"] >= 76
        assert tot["gain_vs_phase27"] >= 24
        assert tot["causal_feedback_gain"] >= 80
        assert tot["wrong_target_ctrl"] <= 6
        assert tot["wrong_ref_ctrl"] <= 12
        cb = res["banks"]["kauri-CB"]
        da = res["banks"]["kauri-DA"]
        assert cb["adaptive_correct"] >= 145
        assert da["adaptive_correct"] >= 235
        assert cb["open_set_falsification"]["mean_auroc"] >= 0.60
        assert da["open_set_falsification"]["mean_auroc"] >= 0.90
        assert da["open_set_falsification"]["mean_in_gallery_act_acc"] >= 0.96


def test_phase28_pillar4a_depth3_and_depth4_autonomous_invention() -> None:
    res = run_depth3_autonomous_invention_audit(dims=(4, 5), seeds=(28001, 28002, 28003))
    assert res["ok"] is True
    assert res["strict_depth3_achieved_d4"] is True
    assert res["strict_depth4_achieved_d5"] is True
    assert res["all_knockout_controls_blocked"] is True
    for r in res["runs"]["d5"]:
        assert r["full_promoted"]["max_depth"] == 4
        assert r["full_promoted"]["blocks_resolved"] == 32
        assert r["no_promotion_ctrl"]["max_depth"] == 1
        assert r["knockout_depth2_ctrl"]["max_depth"] == 2
        assert r["raw_column_ablation"]["unique_all"] is False
        assert r["shuffled_oracle_null"]["inconsistency_detected"] is True


def test_phase28_pillar4b_q34_consequence_inversion_and_runtime_v5(tmp_path: Path) -> None:
    res = run_q34_consequence_inversion_audit()
    assert res["ok"] is True
    assert res["maps_checked"] == 1392
    assert res["orbits_total"] == 696
    assert res["symmetric_binary_consequences_enumerated"] == 256
    assert res["symmetric_orbits_resolved"] == 0
    assert res["asymmetric_1trial_orbits_resolved"] == 696
    assert res["early_commit_worst_score_over_48"] == 12
    assert res["deferred_gauge_score_over_48"] == 36
    assert res["noisy_p34_n_min_delta_005"] == 9
    assert res["noisy_p34_n_min_delta_001"] == 19

    rt = EigenBuddyRuntimeV5(tmp_path / "rt_p28")
    smoke = rt.run_compass_frontier_suite(include_kauri=False)
    assert smoke["ok"] is True
    assert smoke["c_wall_0_to_4_crossed"] is False
    assert "torch" not in sys.modules
