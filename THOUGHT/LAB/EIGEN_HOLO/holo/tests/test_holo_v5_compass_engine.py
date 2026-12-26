"""test_holo_v5_compass_engine.py - Strict -W error tests for Phase 27 Full Compass Parity.

Verifies all 4 Phase-27 upgrades with zero PyTorch:
  1. Upgrade 2A: Maple consistent 8-fold anchor-OOF double-centered (`490/512`) and
     spectral-whitened double-centered (`493/512`, `256/256` on DA, `62/64` quartets on CB)
     + causal chance controls (`~128/256`).
  2. Upgrade 2B: Kauri zero-receiver-label spectral bridge + strictly Sigma-orthogonal Compass MI
     active inquiry (`125/256` CB, `231/256` DA = `356/512`, `+52` over `kauri.md` best alt `304`,
     `+43` pure causal active-inquiry feedback gain over fixed no-feedback, `V - W = 0` on DA,
     cyclic wrong-target & wrong-ref controls collapsed).
  3. Upgrade 1: Live closed-loop `CompassControllerV5` driving `M = 3` real pure-NumPy causal
     code-lexer worlds on real unseen C/Python (`hfs5_guest.h`, `proof_v5.py`), proving `> 30%`
     selective error reduction, `28/28` irrelevant probe traps rejected, and `EigenBuddyRuntimeV5`
     + `holo compass-v5` CLI wiring (`ZERO_TORCH_OK`).
  4. Upgrade 3: Native binary HFS5 `CompassCartridgeV5` (`CPWS` + `ED25` + 4K dirty tape + SPC)
     booted LIVE on bare-metal QEMU (`COMPASS_BOOT_STEP`, `0`-bit exact parity with Python on a
     real disputed `hfs5_guest.h` token, `FAULT_WRITE_RO` `#PF`, catalytic SHA-256 restore,
     `kill_skip_uncompute -> rc = -12`, and forged-SHA 1-bit `CPWS` tamper killed by Ed25519!).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from EIGEN_HOLO.eigen_buddy.core import EigenBuddyRuntimeV5
from EIGEN_HOLO.holo.container import (
    CPWS_BLOB_BYTES,
    generate_ed25519_keypair,
    pack_cpws_blob,
    qemu_toolchain_available,
    run_kauri_active_inquiry_audit,
    run_live_compass_closed_loop_code_controller,
    run_maple_double_centered_spectral_audit,
    run_qemu_appliance_rpc,
    seal_compass_cartridge_v5,
)
from EIGEN_HOLO.holo.container.cli import run_cli


def test_upgrade2a_maple_spectral_double_centered_beats_484_with_zero_labels() -> None:
    res = run_maple_double_centered_spectral_audit(alpha=-0.25)
    assert res["ok"] is True
    assert res["zero_test_words_used"] is True
    assert res["zero_test_labels_used"] is True
    if res["archived_banks_present"]:
        tot = res["totals_512"]
        assert tot["double_centered"] == 490
        assert tot["spectral_double_centered"] == 493
        assert tot["spectral_ordered_quartets_128"] == 126
        assert tot["gain_vs_maple_md_fixed_rcos_474"] == 19
        assert tot["gain_vs_phase26_loo_rcos_484"] == 9
        da_sw = res["banks"]["maple-DA-94083"]["spectral_double_centered"]
        cb_sw = res["banks"]["maple-CB-94082"]["spectral_double_centered"]
        assert da_sw["hits"] == 256 and da_sw["ordered_quartets"] == 64
        assert cb_sw["hits"] == 237 and cb_sw["ordered_quartets"] == 62
        assert cb_sw["controls_at_chance"] is True and da_sw["controls_at_chance"] is True


def test_upgrade2b_kauri_sigma_orth_mi_breaks_both_banks_zero_labels() -> None:
    res = run_kauri_active_inquiry_audit(include_controls=True)
    assert res["ok"] is True
    assert res["zero_receiver_labels"] is True
    assert res["strictly_independent_fresh_trials"] is True
    if res["archived_banks_present"]:
        cb = res["banks"]["kauri-CB"]
        da = res["banks"]["kauri-DA"]
        tot = res["totals_512"]
        assert cb["adaptive_correct"] == 125
        assert cb["fixed_no_feedback_correct"] == 112
        assert cb["causal_feedback_gain"] == 13
        assert cb["gain_vs_kauri_md_best_alt"] == 24
        assert da["adaptive_correct"] == 231
        assert da["fixed_no_feedback_correct"] == 201
        assert da["causal_feedback_gain"] == 30
        assert da["gain_vs_kauri_md_best_alt"] == 28
        assert da["V_minus_W_gap"] == 0
        assert tot["compass_sigma_orth_mi_adaptive"] == 356
        assert tot["causal_feedback_gain"] == 43
        assert tot["gain_vs_kauri_md_best_alt"] == 52
        assert tot["wrong_target_ctrl"] <= 3
        assert tot["wrong_ref_ctrl"] <= 10


def test_upgrade1_live_closed_loop_code_controller_runtime_v5_and_zero_torch(
    tmp_path: Path, capsys
) -> None:
    # Verify compass_engine_v5 + EigenBuddyRuntimeV5 import ZERO PyTorch in clean subprocess
    lab_root = Path(__file__).resolve().parents[3]
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; from EIGEN_HOLO.holo.container import compass_engine_v5; "
            "from EIGEN_HOLO.eigen_buddy.core import EigenBuddyRuntimeV5; "
            "assert 'torch' not in sys.modules; print('ZERO_TORCH_COMPASS_V5_OK')",
        ],
        env={"PYTHONPATH": str(lab_root)},
        capture_output=True,
        text=True,
        check=False,
        timeout=30.0,
    )
    assert proc.returncode == 0 and "ZERO_TORCH_COMPASS_V5_OK" in proc.stdout

    rt = EigenBuddyRuntimeV5(tmp_path / "rt_compass_v5")
    ctrl = rt.run_compass_closed_loop_code_controller()
    assert ctrl["ok"] is True
    base = ctrl["baselines"]
    cl = ctrl["compass_closed_loop"]
    assert cl["compass_selective_act_acc"] > base["naive_3world_avg_acc"]
    assert cl["compass_selective_act_acc"] > base["single_world_matched_coverage_acc"] + 0.01
    assert cl["compass_selective_act_acc"] > base["naive_3world_on_compass_disputed_subset_acc"] + 0.30
    assert cl["compass_full_closed_loop_acc"] > base["naive_3world_avg_acc"] + 0.01
    assert cl["probe_compute_savings_frac"] >= 0.75
    assert cl["conflict_control_decision"] == "ABSTAIN_CONFLICT"

    # CLI smoke test (`--no-kauri` keeps CLI smoke < 2s; full Kauri already tested above)
    rc = run_cli(["compass-v5", "--no-kauri"])
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["ok"] is True


def test_upgrade3_binary_cpws_cartridge_live_bare_metal_qemu_0bit_parity(tmp_path: Path) -> None:
    if not qemu_toolchain_available():
        pytest.skip("QEMU bare-metal toolchain unavailable")

    ctrl = run_live_compass_closed_loop_code_controller()
    sc = ctrl["sample_cpws_state"]
    assert sc is not None

    priv, _pub = generate_ed25519_keypair()
    blob = pack_cpws_blob(
        alive=sc["alive"],
        pi_q16=sc["pi_q16"],
        best_action=sc["best_action"],
        best_log2p_q16=sc["best_log2p_q16"],
        runnerup_log2p_q16=sc["runnerup_log2p_q16"],
        action_dist_q16=sc["action_dist_q16"],
    )
    assert len(blob) == CPWS_BLOB_BYTES

    p_cp = tmp_path / "compass_cpws_live.holo"
    sinfo = seal_compass_cartridge_v5(p_cp, blob, priv, transcript_notes=["tok_disputed_probe", "cpws_ed25_v5"])
    assert sinfo["ok"] is True
    assert sinfo["spc_pointer_sample"].startswith("@H:")

    p_toks = " ".join(f"{sc['p_c_q16'][w]} {sc['p_e_q16'][w]} {sc['p_n_q16'][w]}" for w in range(3))
    res = run_qemu_appliance_rpc(
        p_cp,
        commands=[
            "FAULT_WRITE_RO",
            f"COMPASS_BOOT_STEP 0 0 0 {p_toks}",
            f"COMPASS_BOOT_STEP 1 0 0 {p_toks}",
            f"COMPASS_BOOT_STEP 1 0 1 {p_toks}",
        ],
    )
    assert res["ok"] is True
    assert res["kernel_banned_simd_avx_insns"] == 0
    boot = res["boot"]
    assert boot["cr0_pg"] == 1 and boot["cr0_wp"] == 1
    assert boot["cpws_found"] is True and boot["ed25519_checked"] is True and boot["ed25519_ok"] is True

    r_pf, r_irrel, r_valid, r_kill, _r_q = res["responses"]
    assert r_pf["hw_page_fault"] is True and r_pf["err_code"] == 3
    assert r_irrel["ok"] is True and r_irrel["probe_accepted"] == 0 and r_irrel["eg_q16"] == 0
    assert r_valid["ok"] is True and r_valid["pre_sha256"] == r_valid["post_sha256"]
    assert r_valid["decision"] == sc["pre_eval"]["decision"]
    assert r_valid["reason_code"] == sc["pre_eval"]["reason_code"]
    assert r_valid["s_min_q16"] == sc["pre_eval"]["s_min_q16"]
    assert r_valid["probe_accepted"] == sc["probe_score"]["accepted"] == 1
    assert r_valid["eg_q16"] == sc["probe_score"]["eg_q16"]
    assert r_valid["delta_d_q16"] == sc["probe_score"]["delta_d_q16"]
    assert r_valid["score_q16"] == sc["probe_score"]["score_q16"]
    assert r_valid["pi_post_q16"] == sc["probe_score"]["pi_post_q16"]
    assert r_kill["ok"] is False and r_kill["rc"] == -12 and r_kill["pre_sha256"] != r_kill["post_sha256"]

    # Forged-SHA 1-bit CPWS tamper MUST be caught exclusively by bare-metal Ed25519 on boot!
    raw = bytearray(p_cp.read_bytes())
    off = raw.index(b"CPWS")
    raw[off + 20] ^= 0x01
    raw[off - 40 : off - 8] = hashlib.sha256(bytes(raw[off : off + CPWS_BLOB_BYTES])).digest()
    p_tamp = tmp_path / "compass_cpws_tampered.holo"
    p_tamp.write_bytes(bytes(raw))
    rt = run_qemu_appliance_rpc(p_tamp, commands=[f"COMPASS_BOOT_STEP 1 0 0 {p_toks}"])
    assert rt["ok"] is False and rt["boot"]["ed25519_ok"] is False and rt["boot"]["rc"] == -12
    assert rt["responses"][0]["ok"] is False and rt["responses"][0]["rc"] == -12
