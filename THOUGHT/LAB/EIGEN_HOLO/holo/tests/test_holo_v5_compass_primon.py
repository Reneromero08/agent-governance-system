"""test_holo_v5_compass_primon.py - Strict -W error tests for Phase 26 Compass & Primon Resurgence.

Covers all three zero-PyTorch pillars:
  1. Pillar 1: Maple Zero-Label Cross-Frame Calibration (CB/DA archived banks + synthetic
     anisotropic frame-shift holdout + Law III neutral-pair synergy + causal chance controls).
  2. Pillar 2: Live Zero-Float Q16 Compass Active-Inquiry Epistemic Kernel in BOTH
     `EigenBuddyRuntimeV5` AND bare-metal QEMU (`COMPASS_EVAL`, `COMPASS_SCORE_PROBE`,
     exact 0-bit integer parity across all 7 safety rules and 4 probe traps).
  3. Pillar 3: Primon `outside_inventory` verification + pre-announced `p=4099` cubic oldspace
     evasion vs Ed25519 Commit-Before-Challenge (`PMCM` + `ED25`) live on bare-metal QEMU
     (`PRIMON_COMMIT_VERIFY` honest pass, cheating cubic caught, post-challenge tamper `rc=-12`).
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
    COMPASS_DECISION_ABSTAIN_CONFLICT,
    COMPASS_DECISION_ABSTAIN_UNRESOLVED,
    COMPASS_DECISION_ACT,
    COMPASS_DECISION_PROBE_PAGE,
    PRIMON_FIELD_PRIME,
    compass_evaluate_state_q16,
    compass_log2_q16,
    compass_score_probe_q16,
    eval_primon_poly_mod_p,
    generate_ed25519_keypair,
    qemu_toolchain_available,
    run_compass_active_inquiry_loop,
    run_maple_zerolabel_calibration_audit,
    run_phase26_compass_primon_suite,
    run_primon_commit_before_challenge_audit,
    run_qemu_appliance_rpc,
    seal_primon_commitment_cartridge,
)
from EIGEN_HOLO.holo.container.cli import run_cli


def test_pillar1_maple_zerolabel_calibration_synergy_and_controls() -> None:
    res = run_maple_zerolabel_calibration_audit(seed=20261226)
    assert res["ok"] is True
    assert res["zero_test_words_used_for_loo_calibration"] is True
    assert res["zero_test_labels_used"] is True
    assert res["self_dot_diagonal_strictly_masked"] is True

    if res["archived_banks_present"]:
        cb = res["banks"]["maple-CB-94082"]
        da = res["banks"]["maple-DA-94083"]
        # Exact reproduction of frozen maple.md baselines
        assert cb["frozen_maple_stale_hits"] == 208
        assert da["frozen_maple_stale_hits"] == 155
        assert cb["row_centered_cos_fixed_hits"] == 223
        assert da["row_centered_cos_fixed_hits"] == 251
        # Zero-label off-diagonal LOO reference-anchor calibration beats frozen Maple & fixed cosine!
        assert cb["maple_zero_label_loo_med_hits"] == 229
        assert da["maple_zero_label_loo_med_hits"] == 250
        assert da["maple_zero_label_loo_ordered_quartets"] == 64
        assert res["totals_512"]["maple_zero_label_loo_med"] == 479
        assert res["totals_512"]["maple_loo_recovered_vs_frozen"] == 116
        assert res["totals_512"]["row_cos_zero_label_loo_med"] == 484
        assert res["totals_512"]["maple_unlabeled_stream_otsu"] == 482
        # Law III neutral-pair synergy uniquely identifies (s2, s6)
        assert cb["law3_neutral_pair_synergy"]["exact_pair_identified"] is True
        assert da["law3_neutral_pair_synergy"]["exact_pair_identified"] is True
        assert cb["law3_neutral_pair_synergy"]["single_channel_aucs"]["s2"] == 0.5
        assert cb["law3_neutral_pair_synergy"]["single_channel_aucs"]["s6"] == 0.5
        assert cb["law3_neutral_pair_synergy"]["target_pair_auc"] > 0.90
        # Mandatory causal controls collapse to ~128/256 chance
        assert cb["causal_controls"]["controls_at_chance"] is True
        assert da["causal_controls"]["controls_at_chance"] is True

    # Fresh unseen synthetic anisotropic shift holdout (per-anchor offset breaks row-centering!)
    synth = res["synthetic_anisotropic_holdout"]
    assert synth["ok"] is True
    assert synth["mean_stale_acc"] <= 0.60
    assert synth["mean_zero_label_loo_maple_acc"] >= 0.90
    assert synth["mean_zero_label_loo_maple_acc"] > synth["mean_zero_label_loo_rcos_acc"] + 0.05


def test_pillar2_compass_q16_kernel_and_runtime_v5_zero_torch(tmp_path: Path) -> None:
    # Verify compass_primon_v5 imports ZERO PyTorch in a clean subprocess
    lab_root = Path(__file__).resolve().parents[3]
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; from EIGEN_HOLO.holo.container import compass_primon_v5; "
            "from EIGEN_HOLO.eigen_buddy.core import EigenBuddyRuntimeV5; "
            "assert 'torch' not in sys.modules; print('ZERO_TORCH_COMPASS_OK')",
        ],
        env={"PYTHONPATH": str(lab_root)},
        capture_output=True,
        text=True,
        check=False,
        timeout=30.0,
    )
    assert proc.returncode == 0 and "ZERO_TORCH_COMPASS_OK" in proc.stdout

    # Verify exact power-of-2 log2 anchors
    assert compass_log2_q16(65536) == 0
    assert compass_log2_q16(32768) == -65536
    assert compass_log2_q16(131072) == 65536

    loop = run_compass_active_inquiry_loop()
    assert loop["ok"] is True
    assert loop["step0_non_unanimous"]["decision"] == COMPASS_DECISION_PROBE_PAGE
    assert loop["probes"]["irrelevant_trap"]["accepted"] == 0
    assert loop["probes"]["irrelevant_trap"]["eg_q16"] == 0
    assert loop["probes"]["conflict_trap"]["accepted"] == 0
    assert loop["probes"]["disagreement_increasing_trap"]["accepted"] == 0
    assert loop["probes"]["disagreement_increasing_trap"]["delta_d_q16"] < 0
    assert loop["probes"]["valid_discriminating_probe"]["accepted"] == 1
    assert loop["safety_guards"]["singleton_anti_mode_collapse"]["injected_rival"] == 1
    assert loop["safety_guards"]["singleton_anti_mode_collapse"]["decision"] == COMPASS_DECISION_PROBE_PAGE
    assert loop["safety_guards"]["contradictory_pages"]["decision"] == COMPASS_DECISION_ABSTAIN_CONFLICT
    assert loop["safety_guards"]["zero_surviving_worlds"]["decision"] == COMPASS_DECISION_ABSTAIN_UNRESOLVED
    assert loop["step1_safe_act"]["decision"] == COMPASS_DECISION_ACT
    assert loop["step1_safe_act"]["chosen_action"] == 0

    # Wire check through EigenBuddyRuntimeV5 facade
    rt = EigenBuddyRuntimeV5(tmp_path / "rt_compass")
    assert rt.compass_run_active_inquiry()["ok"] is True
    st = rt.compass_evaluate_state(
        alive=[1, 0],
        best_action=[0, 0],
        best_log2p_q16=[-10000, -10000],
        runnerup_log2p_q16=[-200000, -200000],
        sigma_delta_q16=65536,
        w_other_q16=0,
    )
    assert st["decision"] == COMPASS_DECISION_PROBE_PAGE and st["injected_rival"] == 1


def test_pillar3_primon_commit_before_challenge_and_cli(capsys) -> None:
    res = run_primon_commit_before_challenge_audit(seed=20261226)
    assert res["ok"] is True
    gt = res["ground_truth"]
    assert gt["level"] == 12451
    assert gt["unique_cube_bracket_ok"] is True
    assert gt["sturm_bound"] == 1037
    assert gt["signed_questions"] == 163
    assert gt["held_correct"] == "32/32"
    assert gt["copy_correct"] == "18/32"

    pre = res["preannounced_evasion_p4099"]
    assert pre["preannounced_evasion_confirmed"] is True
    assert pre["evasion_residual_at_preannounced_w"] < 1e-12
    assert pre["residual_at_unannounced_fresh_w"] > 1e-6

    cbc = res["commit_before_challenge"]
    assert cbc["honest_newform_all_pass"] is True
    assert cbc["empirical_detection_rate"] == 1.0
    assert cbc["schwartz_zippel_miss_upper_bound"] < 1e-6

    # Full suite + CLI smoke test
    suite = run_phase26_compass_primon_suite(seed=20261226)
    assert suite["ok"] is True
    rc = run_cli(["compass-primon", "--seed", "20261226"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True


def test_bare_metal_qemu_compass_0bit_parity_and_primon_commit_verify(tmp_path: Path) -> None:
    if not qemu_toolchain_available():
        pytest.skip("QEMU bare-metal toolchain unavailable")

    priv, _pub = generate_ed25519_keypair()

    # 1. Honest Primon Newform cartridge + Compass Q16 0-bit parity across all safety rules & probes
    p_hon = tmp_path / "primon_honest.holo"
    seal_info = seal_primon_commitment_cartridge(p_hon, [1, 0, 0, 0], priv)
    assert seal_info["ok"] is True

    l7 = compass_log2_q16(57344)
    l1 = compass_log2_q16(8192)
    eval_cases = [
        ([1, 1, 1], [0, 0, 1], [l7, l7, l7], [l1, l1, l1], 65536, 6554, 0, 0, 1),   # non-unanimous -> PROBE
        ([1, 0, 0], [0, 0, 1], [l7, l7, l7], [l1, l1, l1], 65536, 6554, 0, 0, 1),   # M=1 singleton -> inject rival
        ([0, 0, 0], [0, 0, 1], [l7, l7, l7], [l1, l1, l1], 65536, 6554, 0, 0, 1),   # M=0 -> ABSTAIN_UNRESOLVED
        ([1, 1, 0], [0, 0, 1], [l7, l7, l7], [l1, l1, l1], 65536, 6554, 0, 1, 1),   # conflict -> ABSTAIN_CONFLICT
        ([1, 1, 0], [0, 0, 1], [l7, l7, l7], [l1, l1, l1], 65536, 22938, 0, 0, 1),  # w_other >= 0.35 -> PROBE
        ([1, 1, 0], [0, 0, 1], [l7, l7, l7], [l1, l1, l1], 65536, 6554, 1, 0, 1),   # unchecked_conv -> PROBE
        ([1, 1, 0], [0, 0, 1], [l7, l7, l7], [l1, l1, l1], 200000, 6554, 0, 0, 1),  # S_min <= 1 -> PROBE
        ([1, 1, 0], [0, 0, 1], [l7, l7, l7], [l1, l1, l1], 65536, 6554, 0, 0, 1),   # all gates ok -> ACT!
    ]
    cmds = []
    for alive, bact, bl2, rl2, sig, woth, uconv, pcon, cprb in eval_cases:
        w_toks = " ".join(f"{alive[w]} {bact[w]} {bl2[w]} {rl2[w]}" for w in range(3))
        cmds.append(f"COMPASS_EVAL 3 {sig} {woth} {uconv} {pcon} {cprb} {w_toks}")

    probe_cases = [
        (0, 0, [58982, 58982, 6554], [6554, 6554, 6554]),   # irrelevant trap
        (1, 1, [58982, 58982, 6554], [6554, 6554, 6554]),   # conflict trap
        (1, 0, [26214, 26214, 58982], [6554, 6554, 6554]),  # disagreement-increasing trap
        (1, 0, [58982, 58982, 3277], [6554, 6554, 3277]),   # valid discriminating probe
    ]
    adist = [[57344, 8192], [57344, 8192], [8192, 57344]]
    pi0 = [21845, 21845, 21846]
    pc0 = [32768, 32768, 32768]
    for rel, ccon, pe, pn in probe_cases:
        w_toks = " ".join(f"1 {pi0[w]} {pc0[w]} {pe[w]} {pn[w]} {adist[w][0]} {adist[w][1]}" for w in range(3))
        cmds.append(f"COMPASS_SCORE_PROBE 3 2 {rel} {ccon} 32768 3277 {w_toks}")

    cmds.append("PRIMON_COMMIT_VERIFY 5 29 61 113")
    res_h = run_qemu_appliance_rpc(p_hon, cmds)
    assert res_h["ok"] is True
    assert res_h["kernel_banned_simd_avx_insns"] == 0
    assert res_h["boot"]["pmcm_found"] is True and res_h["boot"]["ed25519_ok"] is True

    # Exact 0-bit integer parity check for all 8 COMPASS_EVAL calls
    for i, args in enumerate(eval_cases):
        py_r = compass_evaluate_state_q16(*args)
        q_r = res_h["responses"][i]
        for k in ("decision", "reason_code", "m_alive", "injected_rival", "unanimous", "chosen_action", "min_margin_q16", "s_min_q16"):
            assert q_r[k] == py_r[k], f"COMPASS_EVAL parity mismatch case={i} key={k}: qemu={q_r[k]} py={py_r[k]}"

    # Exact 0-bit integer parity check for all 4 COMPASS_SCORE_PROBE calls
    for j, (rel, ccon, pe, pn) in enumerate(probe_cases):
        py_p = compass_score_probe_q16([1, 1, 1], pi0, adist, pc0, pe, pn, relevant=rel, causes_conflict=ccon)
        q_p = res_h["responses"][len(eval_cases) + j]
        for k in ("accepted", "eg_q16", "d_pre_q16", "d_post_q16", "delta_d_q16", "score_q16", "pi_post_q16"):
            assert q_p[k] == py_p[k], f"COMPASS_SCORE_PROBE parity mismatch case={j} key={k}: qemu={q_p[k]} py={py_p[k]}"

    # Honest Primon commitment passes all 4 post-commit challenges
    q_hon = res_h["responses"][len(eval_cases) + len(probe_cases)]
    assert q_hon["ok"] is True and q_hon["rc"] == 0
    assert q_hon["level"] == 12451 and q_hon["bracket_ok"] is True and q_hon["sturm_ok"] is True
    assert q_hon["evals"] == [1, 1, 1, 1] and q_hon["detected_oldspace"] is False

    # 2. Cheating cubic oldspace commitment: evades pre-announced (17, 73), CAUGHT on fresh (5, 29, 61, 113)!
    cheat_c = [1, (17 * 73) % PRIMON_FIELD_PRIME, (-(17 + 73)) % PRIMON_FIELD_PRIME, 1]
    p_ch = tmp_path / "primon_cheat.holo"
    seal_primon_commitment_cartridge(p_ch, cheat_c, priv)
    res_c = run_qemu_appliance_rpc(
        p_ch,
        commands=[
            "PRIMON_COMMIT_VERIFY 17 73 17 73",
            "PRIMON_COMMIT_VERIFY 5 29 61 113",
        ],
    )
    assert res_c["ok"] is True and res_c["boot"]["ed25519_ok"] is True
    assert res_c["responses"][0]["evaded"] is True and res_c["responses"][0]["ok"] is True
    q_caught = res_c["responses"][1]
    assert q_caught["detected_oldspace"] is True and q_caught["ok"] is False and q_caught["rc"] == -12
    assert q_caught["evals"] == [eval_primon_poly_mod_p(cheat_c, z) for z in (5, 29, 61, 113)]

    # 3. Post-challenge tampering of PMCM payload with forged block SHA -> KILLED by bare-metal Ed25519!
    raw = bytearray(p_ch.read_bytes())
    pm_off = raw.index(b"PMCM")
    raw[pm_off + 32] ^= 0x01
    # Even if attacker recomputes raw HFS5 block SHA-256, bare-metal Ed25519 rejects it!
    raw[pm_off - 40 : pm_off - 8] = hashlib.sha256(bytes(raw[pm_off : pm_off + 92])).digest()
    p_tamp = tmp_path / "primon_tampered.holo"
    p_tamp.write_bytes(bytes(raw))
    res_t = run_qemu_appliance_rpc(p_tamp, commands=["PRIMON_COMMIT_VERIFY 5 29 61 113"])
    assert res_t["ok"] is False and res_t["boot"]["ed25519_ok"] is False and res_t["boot"]["rc"] == -12
    assert res_t["responses"][0]["ok"] is False and res_t["responses"][0]["rc"] == -12
