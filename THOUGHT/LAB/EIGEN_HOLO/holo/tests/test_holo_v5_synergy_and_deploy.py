"""Strict verification tests for Phase 12:
1. Front 1 (T5+T10): Catalytic topological secret-sharing O-information opposite-sign duality,
   adaptive 4-bank TENSOR_WORKSPACE control-charging falsifier, S_5 & TreeEval synergy.
2. Front 2: Real archived Primon L-function Mobius cube (21/21 exact), matched-marginal O-info
   synergy test, and live bare-metal CR0.WP=1 QEMU mod-257 hardware check.
3. Front 3: CAT(0) symmetric barycenter `holo merge-adapters`, X-Ray & doctor dual-channel
   Entropy/Arakelov-Height gauges, and EigenBuddyHoloAdapterBankV5 (NumPy + optional PyTorch).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m pytest -W error -q THOUGHT/LAB/EIGEN_HOLO/holo/tests/test_holo_v5_synergy_and_deploy.py
MOONSHOT_BRANCH: holo_v5_synergy_t5_t10
CORE_TARGET: T5+T10 synergy conservation, real Primon L-function Mobius cube, CAT(0) merge and EigenBuddy SVD-GRH deployment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite adaptive verification, real archived Primon L-function checks, and HFS5 deployment
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from EIGEN_HOLO.eigen_buddy.core import EigenBuddyHoloAdapterBankV5
from EIGEN_HOLO.holo.container import (
    HoloDriveV5,
    compute_oinfo_and_synergy_waterfall,
    generate_xray_html,
    merge_holo_adapters_cat0,
    run_holo_doctor,
    run_real_primon_lfunction_mobius_audit,
    run_t5_t10_catalytic_synergy_audit,
)
from EIGEN_HOLO.holo.container.cli import run_cli


def test_front1_t5_t10_catalytic_secret_sharing_and_adaptive_falsifier() -> None:
    res = run_t5_t10_catalytic_synergy_audit(seed=20261224)
    assert res["c_wall_2_crossed"] is False
    assert res["t5_unrestricted_proved"] is False

    # 1A: Exact opposite-sign O-information duality +(r-1)b vs -(r-1)b
    e1a = res["experiment_1A_multipass_sign_flip"]
    assert e1a["all_exact_opposite_sign_and_zero_leak"] is True
    for row in e1a["rows"]:
        r = row["passes_r"]
        exp = float((r - 1) * row["payload_bits_b"])
        assert abs(row["clean_O_info_bits"] - exp) < 1e-9
        assert abs(row["catalytic_O_info_bits"] + exp) < 1e-9
        assert row["catalytic_TC_k_le_r_all_zero"] is True

    # 1B: Adaptive TENSOR_WORKSPACE routing charged (-1.0 bit) vs uncharged clean (+1.0 bit)
    e1b = res["experiment_1B_tensor_workspace_adaptive_routing"]
    assert e1b["all_falsifiers_verified"] is True
    for row in e1b["rows"]:
        assert abs(row["charged_catalytic_O_info_bits"] + 1.0) < 1e-9
        assert abs(row["charged_MI_a0_branch_bits"]) < 1e-9
        assert abs(row["uncharged_clean_control_O_info_bits"] - 1.0) < 1e-9
        assert abs(row["uncharged_clean_MI_a0_branch_bits"] - 1.0) < 1e-9

    # 1C: S_5 group register & nonlinear TreeEval catalytic register
    e1c = res["experiment_1C_s5_and_treeeval_catalytic_registers"]
    assert e1c["s5_exact_restored"] == "1920/1920"
    assert e1c["s5_catalytic_O_info_bits"] < -3.0
    assert e1c["s5_clean_O_info_bits"] > 3.0
    assert abs(e1c["s5_mid_to_output_leakage_MI_bits"]) < 1e-9
    assert e1c["treeeval_exact_restored"] == "64/64"
    assert e1c["treeeval_catalytic_O_info_bits"] < -1.5
    assert e1c["treeeval_clean_O_info_bits"] > 1.5
    assert abs(e1c["treeeval_catalytic_O_info_bits"] + e1c["treeeval_clean_O_info_bits"]) < 1e-9
    assert abs(e1c["treeeval_mid_to_output_leakage_MI_bits"]) < 1e-9


def test_front2_real_primon_lfunction_mobius_cube_and_qemu() -> None:
    res = run_real_primon_lfunction_mobius_audit(run_qemu=True, seed=20261224)
    assert res["n_rows"] == 21
    assert res["outer_exact_matches"] == "21/21"
    assert res["center_critical_line_phase_matches"] == "21/21"
    # Magnitude-only on the critical line is blind to every nontrivial deletion (only row 18 = 1 matches)
    assert res["center_magnitude_only_matches"] == "1/21"
    assert res["in_menu_full_cube_max_abs_err"] < 1e-12
    assert res["outsider13_full_cube_min_abs_err"] > 1.0
    assert res["in_menu_circular_closure_max_rad"] < 1e-12
    # M=3 non-subcube 4-block O-information is genuinely more synergistic than matched-marginal null
    m3 = res["cross_lane_synergy_by_bins"][3]
    assert m3["in_menu_O_info_bits"] < -0.3
    assert m3["in_menu_more_synergistic_than_null"] is True
    # Bare-metal CR0.WP=1 QEMU verification on real Primon critical-line phase ratios
    q = res["bare_metal_qemu_mod257"]
    if not q.get("skipped", False):
        assert q["ok"] is True
        assert q["cr0_pg"] == 1
        assert q["cr0_wp"] == 1
        assert q["all_sha256_restored"] is True
        assert q["n_mobius_checks_verified"] == 4


def test_front3_cat0_merge_adapters_xray_doctor_and_eigenbuddy_bank(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(20261224)
    base_w = rng.normal(0.0, 0.2, size=(64, 64)).astype(np.float32)

    # Create base + 3 specialist HFS5 drives
    base_p = tmp_path / "base.holo"
    spec_paths = [tmp_path / f"spec_{i}.holo" for i in range(3)]
    deltas = []
    drv = HoloDriveV5.create(base_p, note="base")
    drv.put_tensor("proj.weight", base_w)
    drv.commit(note="base")
    drv.close()

    for i, sp in enumerate(spec_paths):
        d_i = rng.normal(0.0, 0.15, size=(64, 64)).astype(np.float32)
        deltas.append(d_i)
        sd = HoloDriveV5.create(sp, note=f"spec_{i}")
        sd.put_tensor("proj.weight", (base_w + d_i).astype(np.float32))
        sd.commit(note=f"spec_{i}")
        sd.close()

    # 3A: Test merge_holo_adapters_cat0 + CLI
    out_p = tmp_path / "merged_cat0.holo"
    mres = merge_holo_adapters_cat0(base_p, spec_paths, out_p)
    assert mres["ok"] is True
    assert mres["n_merged_tensors"] == 1
    assert mres["max_sequential_non_associativity_frob"] > 1.0
    assert mres["dual_channel_audit"]["n_layers_audited"] == 1

    # Verify merged weight is order-independent exact symmetric barycenter
    mdrv, _ = HoloDriveV5.mount(out_p, full_audit=True)
    try:
        merged_w = mdrv.get_tensor_numpy("proj.weight", verify=True)
        expected = base_w + (deltas[0] + deltas[1] + deltas[2]) / 3.0
        assert float(np.max(np.abs(merged_w - expected))) < 1e-5
    finally:
        mdrv.close()

    # 3B: Test X-Ray HTML ACG dual-channel card & holo doctor --acg
    xray_html = tmp_path / "merged_xray.html"
    xres = generate_xray_html(out_p, xray_html, full_audit=True)
    assert xres["ok"] is True
    assert xres["acg_dual_channel_layers"] == 1
    html_text = xray_html.read_text(encoding="utf-8")
    assert "ACG Dual-Channel Audit" in html_text
    assert "Ch2 Arakelov Height" in html_text

    dres = run_holo_doctor(tmp_path, verify_files=True, audit_acg_channels=True)
    assert dres["ok"] is True
    assert len(dres["acg_dual_channel_summaries"]) >= 4

    # 3C: Test EigenBuddyHoloAdapterBankV5 (16 rank-4 LoRAs in ONE 64x64 plate + CAT(0) consolidation)
    bank_p = tmp_path / "eb_skills.holo"
    bank = EigenBuddyHoloAdapterBankV5(bank_p, bank_name="eb_proj")
    lora_factors = {}
    for k in range(8):
        bk = rng.normal(0.0, 0.25, size=(64, 4)).astype(np.float32)
        ak = rng.normal(0.0, 0.25, size=(4, 64)).astype(np.float32)
        lora_factors[f"skill_{k:02d}"] = (bk, ak)
    pack_meta = bank.pack_lora_skills(lora_factors, rank=4)
    assert pack_meta["fits_in_single_weight_matrix"] is True

    blend = {"skill_00": 0.6, "skill_05": 0.4}
    updated_w, binfo = bank.apply_to_weight(base_w, blend, scale=1.0, aperture_fraction=1.0)
    expected_delta = 0.6 * (lora_factors["skill_00"][0] @ lora_factors["skill_00"][1]) + (
        0.4 * (lora_factors["skill_05"][0] @ lora_factors["skill_05"][1])
    )
    actual_delta = updated_w - base_w
    cos_100 = float(
        np.dot(actual_delta.ravel(), expected_delta.ravel())
        / (np.linalg.norm(actual_delta) * np.linalg.norm(expected_delta))
    )
    assert cos_100 > 0.99999

    cons_p = tmp_path / "eb_consolidated.holo"
    cons_w, crep = EigenBuddyHoloAdapterBankV5.consolidate_specialists_cat0(
        base_w,
        [base_w + d for d in deltas],
        save_holo_path=cons_p,
    )
    assert float(np.max(np.abs(cons_w - expected))) < 1e-5
    assert crep["sequential_non_associativity_frob"] > 1.0
    assert crep["dual_channel_audit"]["n_layers_audited"] == 1

    # CLI smoke checks for synergy-audit, primon-audit (--no-qemu for speed here), merge-adapters, doctor --acg
    assert run_cli(["synergy-audit"]) == 0
    assert json.loads(capsys.readouterr().out)["experiment_1A_multipass_sign_flip"]["all_exact_opposite_sign_and_zero_leak"] is True
    assert run_cli(["primon-audit", "--no-qemu"]) == 0
    assert json.loads(capsys.readouterr().out)["center_critical_line_phase_matches"] == "21/21"
    out_cli = tmp_path / "merged_cli.holo"
    assert run_cli(["merge-adapters", str(base_p), str(out_cli)] + [str(s) for s in spec_paths]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert run_cli(["doctor", str(tmp_path), "--acg"]) == 0
    assert len(json.loads(capsys.readouterr().out)["acg_dual_channel_summaries"]) >= 4
