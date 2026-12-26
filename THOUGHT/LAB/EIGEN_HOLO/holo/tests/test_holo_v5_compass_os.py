"""test_holo_v5_compass_os.py - Phase 29 Unified Compass OS Tests (ZERO PyTorch, -W error)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

EIGEN_HOLO_ROOT = Path(__file__).resolve().parents[2]
LAB_ROOT = EIGEN_HOLO_ROOT.parent
for p in (str(LAB_ROOT), str(EIGEN_HOLO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from EIGEN_HOLO.holo.container.cli import run_cli
from EIGEN_HOLO.holo.container.compass_os_v5 import (
    run_bare_metal_qemu_catalytic_dreamer_audit,
    run_compass_multilora_grh_plate_audit,
    run_kauri_quantile_auto_oof_audit,
    run_rivals_depth3_signed_involution_audit,
    run_zero_anchor_alien_alignment_q34_audit,
)
from EIGEN_HOLO.eigen_buddy.core.runtime_v5 import EigenBuddyRuntimeV5


def test_step1_bare_metal_qemu_catalytic_dreamer_zero_bit_parity(tmp_path: Path) -> None:
    res = run_bare_metal_qemu_catalytic_dreamer_audit(tmp_path / "dreamer")
    assert res["ok"] is True
    if res.get("qemu_skipped"):
        return
    assert res["kernel_banned_simd_avx_insns"] == 0
    assert res["zero_bit_parity_dirty_tape"] is True
    assert res["zero_bit_parity_zero_state"] is True
    live = res["live_dirty_tape_run"]
    assert live["n_worlds"] == 3
    assert live["act_count"] >= 4
    assert live["probe_count"] >= 4
    assert live["rollback_events"] == live["probe_count"]
    assert live["rollback_steps_total"] >= 10
    assert live["dream_state_err"] == 0
    assert live["max_state_err"] == 0
    assert live["pre_eq_post_sha256"] is True
    sec = res["security"]
    assert sec["hw_pf_err_code"] == 3
    assert sec["kill_skip_uncompute_rc"] == -12
    assert sec["tamper_ed25519_ok"] is False
    assert sec["tamper_dream_rc"] == -12


def test_step2_compass_multilora_grh_plate_and_50pct_cut(tmp_path: Path) -> None:
    res = run_compass_multilora_grh_plate_audit(tmp_path / "multilora")
    assert res["ok"] is True
    assert res["grh_plate_meta"]["n_skills"] == 8
    assert res["grh_plate_meta"]["fits_in_single_weight_matrix"] is True
    assert res["apertures"]["full_100pct"]["min_lora_cosine"] >= 0.99999
    assert res["apertures"]["full_100pct"]["all_gates_exact"] is True
    assert res["apertures"]["full_100pct"]["alive_after_spc_prune"] == [1, 1, 1, 0, 0]
    assert res["apertures"]["cut_50pct"]["min_lora_cosine"] >= 0.65
    assert res["apertures"]["cut_50pct"]["all_gates_exact"] is True
    if res["real_frozen_transformer_embeddings"]["archived_bank_present"]:
        assert res["real_frozen_transformer_embeddings"]["ok"] is True


def test_step3_kauri_quantile_auto_oof_and_zero_anchor_q34() -> None:
    alien = run_zero_anchor_alien_alignment_q34_audit()
    assert alien["ok"] is True
    assert alien["paired_anchors_used"] == 0
    assert alien["exact_perm_recovery"] == "16/16"
    assert alien["symmetric_consequence_resolved_J"] == "0/16"
    assert alien["asymmetric_q34_1trial_resolved_J"] == "16/16"
    assert alien["max_recovered_Q_abs_err"] < 1e-10

    kauri = run_kauri_quantile_auto_oof_audit(include_local_falsifier=True)
    assert kauri["ok"] is True
    if kauri["archived_banks_present"]:
        assert kauri["banks"]["kauri-CB"]["adaptive_correct_256"] >= 152
        assert kauri["banks"]["kauri-CB"]["oof_rmse_improved"] is True
        assert kauri["banks"]["kauri-DA"]["oof_rmse_improved"] is True
        assert kauri["combined_correct_512"] >= 388
        assert kauri["wrong_target_total"] <= 12
        assert kauri["wrong_ref_total"] <= 15
        assert kauri["local_tangent_honest_falsifier"]["effective_anchors_shrunk"] is True
        assert kauri["local_tangent_honest_falsifier"]["mid_trajectory_retrieval_falsified"] is True


def test_step4_rivals_depth3_signed_involutions_real_24_devices() -> None:
    res = run_rivals_depth3_signed_involution_audit()
    assert res["ok"] is True
    assert res["total_wrong_1536"] == 0
    assert res["total_exact_1536"] > 395
    assert res["total_exact_1536"] > res["no_promotion_ablation_1536"] + 100
    assert res["recursive_devices_24"] == 24
    assert res["shuffled_oracle_false_promotions"] == 0
    assert res["shuffled_oracle_splits_rejected"] == 3
    fams = res["families"]
    assert fams["tree11"]["strict_depth_ge3_full_budget"] >= 4
    assert fams["tree11"]["axis_depth_ge3_full_budget"] == 8
    assert fams["tree11"]["devices_with_dist2_cut_vertex"] == 8
    assert fams["mesh12"]["devices_with_dist2_cut_vertex"] == 1
    assert fams["full13"]["devices_with_dist2_cut_vertex"] == 0
    assert fams["mesh12"]["tight_spanning_axis_depth_ge3"] >= 1
    assert fams["full13"]["tight_spanning_axis_depth_ge3"] >= 1


def test_compass_os_cli_and_runtime_zero_torch(tmp_path: Path, capsys) -> None:
    rt = EigenBuddyRuntimeV5(tmp_path / "rt")
    s_res = rt.run_compass_os_suite(include_kauri=False)
    assert s_res["ok"] is True

    rc = run_cli(["compass-os", "--no-kauri", "--tmp-dir", str(tmp_path / "cli")])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["step1_qemu_catalytic_dreamer"]["ok"] is True
    assert out["step2_compass_multilora_grh"]["ok"] is True
    assert out["step4_rivals_depth3_signed_involutions"]["ok"] is True
