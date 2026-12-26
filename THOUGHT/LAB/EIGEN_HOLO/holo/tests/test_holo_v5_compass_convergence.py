"""test_holo_v5_compass_convergence.py - Strict -W error tests for Phase 30 Cross-Lane Compass Convergence.

Covers all five Phase-30 pillars purely in NumPy + stdlib (ZERO PyTorch, ZERO SciPy):
  1. Pillar 1: Bare-Metal QEMU DRMR v2 Closed-Loop Dream-Steering (`COMPASS_DREAM_STEER`) +
               Anti-Mode-Collapse Singleton Guard + `CAT_CHAT` 4-Hypothesis Unscripted Belief Revision
  2. Pillar 2: Cost-Charged Higher-Order (`k >= 3`) Prospective Disagreement Gating on `kinetic.md`
               (`det4` vs `det4_no_diag` & `det5` vs `det5_no_diag` under anonymous permutations)
  3. Pillar 3: Noisy Zero-Paired-Anchor Cross-Encoder Alignment via Annealed Sinkhorn GW (pure NumPy)
               on synthetic SNR sweep + REAL frozen `kauri-DA` (`239/256` e2e with 0 paired anchors!)
               + honest `kauri-CB` information-theoretic negative ceiling
  4. Pillar 4: CatOS Wave 3 Classical `O(2d)` Real-Orthogonal Catalytic Commutator & Curved-Bulk
               `C_cross` Aperture Diagnostic in `.holo` v5 + Bare-Metal QEMU `CATOS_O2D_COMM`
  5. Pillar 5: Closing `Mesh 12` on `rivals.md` (`428/1,536`, `Mesh 12 = 88/512 > 82`, `0` wrong) +
               Finite-Trace Noisy Primon `-23` Gas Boundary (`eta < 0.5` vs `eta >= 0.5`) + CLI/Runtime
"""
from __future__ import annotations

import json
from pathlib import Path

from EIGEN_HOLO.eigen_buddy.core import EigenBuddyRuntimeV5
from EIGEN_HOLO.holo.container.cli import run_cli
from EIGEN_HOLO.holo.container.compass_convergence_v5 import (
    run_bare_metal_qemu_dream_steering_and_unscripted_belief_audit,
    run_catos_o2d_commutator_and_curved_bulk_audit,
    run_kinetic_cost_charged_higher_order_gate_audit,
    run_noisy_zero_anchor_gw_kauri_audit,
    run_rivals_empirical_bayes_and_primon_gas_audit,
)


def test_phase30_pillar1_qemu_dream_steering_and_catchat_4hyp(tmp_path: Path) -> None:
    res = run_bare_metal_qemu_dream_steering_and_unscripted_belief_audit(tmp_path)
    assert res["ok"] is True
    if res.get("qemu_skipped"):
        return
    assert res["kernel_banned_simd_avx_insns"] == 0
    m3 = res["m3_dream_steer"]
    assert m3["exact_0bit_parity"] is True
    assert m3["steered_act_count"] > m3["raw_act_count"]
    assert m3["causal_act_lift"] >= 8
    assert m3["pruned_worlds_count"] == 1
    assert m3["final_alive_mask"] == 3
    assert m3["dream_steered_commits"] >= 1
    assert m3["dream_state_err"] == 0
    assert m3["max_state_err"] == 0
    assert m3["pre_eq_post"] is True
    assert m3["skip_uncompute_rc"] == -12

    m2 = res["m2_singleton_guard"]
    assert m2["exact_0bit_parity"] is True
    assert m2["pruned_worlds_count"] == 1
    assert m2["singleton_guard_triggers"] >= 1

    sec = res["security_gates"]
    assert sec["hw_page_fault"] is True and sec["err_code"] == 3
    assert sec["tamper_killed"] is True

    cc = res["catchat_4hyp_unscripted_belief_revision"]
    assert cc["branch_w1_parity"] is True and cc["branch_w1_final_action"] == 1
    assert cc["branch_w1_rejected_traps"] >= 2
    assert cc["branch_w2_lone_rival_spawn_parity"] is True
    assert cc["branch_w2_spawned_rivals"] >= 1 and cc["branch_w2_final_n_worlds"] >= 5


def test_phase30_pillar2_kinetic_cost_charged_higher_order_gate() -> None:
    res = run_kinetic_cost_charged_higher_order_gate_audit()
    assert res["ok"] is True
    assert res["identical_zero_pair_graph_det4"] is True
    assert res["identical_zero_pair_graph_det5"] is True

    d4i, d4b = res["det4_intact"], res["det4_no_diag"]
    assert d4i["zero_pair_count"] == d4b["zero_pair_count"] == 48
    assert d4i["compass_exact"] == 36 and d4i["post_grid_query_savings_pct"] >= 85.0
    assert d4b["cheap_shortcut_hallucinations"] == 6
    assert d4b["compass_detected_anomaly"] is True
    assert d4b["compass_exact"] == 36 and d4b["compass_hallucinations"] == 0
    assert d4b["post_grid_query_savings_pct"] >= 80.0

    d5i, d5b = res["det5_intact"], res["det5_no_diag"]
    assert d5i["zero_pair_count"] == d5b["zero_pair_count"] == 100
    assert d5i["compass_exact"] == 100 and d5i["post_grid_query_savings_pct"] >= 90.0
    assert d5b["cheap_shortcut_hallucinations"] == 10
    assert d5b["compass_detected_anomaly"] is True
    assert d5b["compass_exact"] == 100 and d5b["compass_hallucinations"] == 0
    assert d5b["post_grid_query_savings_pct"] >= 85.0


def test_phase30_pillar3_noisy_zero_anchor_gw_kauri() -> None:
    res = run_noisy_zero_anchor_gw_kauri_audit(include_real_kauri=True)
    assert res["ok"] is True
    sw = res["synthetic_snr_sweep"]
    assert sw[0]["exact_hits"] == 32 and sw[1]["exact_hits"] == 32 and sw[2]["exact_hits"] == 32
    assert sw[4]["exact_hits"] < 16

    rk = res["real_kauri"]
    if rk["available"]:
        da = rk["kauri_DA_zero_paired_anchors"]
        assert da["N64"]["exact_word_hits"] >= 58
        assert da["N128"]["exact_word_hits"] >= 110
        assert da["N128"]["e2e_256_unseen_correct"] >= 220
        assert da["N128"]["beats_kauri_md_128_anchor_compass_199"] is True
        assert da["N128"]["beats_kauri_md_128_anchor_best_alt_203"] is True
        cb = rk["kauri_CB_honest_negative_ceiling"]
        assert cb["spurious_perm_outscores_truth"] is True


def test_phase30_pillar4_catos_o2d_and_curved_bulk_qemu(tmp_path: Path) -> None:
    res = run_catos_o2d_commutator_and_curved_bulk_audit(tmp_path)
    assert res["ok"] is True
    for r in res["float64_o2d_commutator"]:
        assert r["norm_drift"] < 1e-12
        assert r["sign_max_err"] == 0.0
        assert r["restore_max_err"] == 0.0
        assert r["extracted_dot_xy"] == r["expected_dot_xy"]
        assert r["backup_bytes"] == 0

    ap = res["holo_grh_aperture_c_cross"]
    assert ap[0]["factor_cosine_survival"] >= 0.9999 and ap[0]["c_cross_residual_bits"] < 0.01
    assert ap[2]["factor_cosine_survival"] >= 0.65
    assert ap[3]["c_cross_residual_bits"] > ap[2]["c_cross_residual_bits"] > ap[1]["c_cross_residual_bits"]

    qo = res["qemu_bare_metal_o2d"]
    if not qo.get("qemu_skipped"):
        assert qo["exact_0bit_parity"] is True
        assert qo["pairs_processed"] == 512
        assert qo["norm_drift_pairs"] == 0
        assert qo["sign_match_errs"] == 0
        assert qo["catalytic_dot_xy"] == qo["expected_dot_xy"]
        assert qo["pre_eq_post"] is True
        assert qo["skip_uncompute_rc"] == -12


def test_phase30_pillar5_rivals_mesh12_primon23_and_cli_runtime(tmp_path: Path, capsys) -> None:
    res = run_rivals_empirical_bayes_and_primon_gas_audit()
    assert res["ok"] is True
    rv = res["rivals_empirical_bayes"]
    assert rv["total_correct"] >= 425 and rv["total_wrong"] == 0
    assert rv["families"]["mesh_12"]["correct"] > 82
    assert rv["families"]["full_13"]["correct"] > 196
    assert rv["families"]["tree_11"]["correct"] > 112
    assert rv["recursive_devices"] == 24
    assert any(d >= 3 for d in rv["families"]["tree_11"]["tree_strict_depths"])

    pm = res["primon_minus23_finite_trace_gas"]
    assert pm["exact_series"]["a2_F"] == -1 and pm["exact_series"]["a4_F"] == 0
    assert pm["exact_series"]["a2_G"] == 0 and pm["exact_series"]["a4_G"] == 1
    assert pm["exact_series"]["l_inf_separation_at_p2"] == 1
    for row in pm["noise_sweep"]:
        assert row["compass_wrong"] == 0
        if row["eta"] < 0.5:
            assert row["compass_correct"] == 200
        else:
            assert row["compass_abstain"] > 0 and row["naive_wrong"] > 0

    # Verify CLI + EigenBuddyRuntimeV5 zero-PyTorch facade
    rc = run_cli(["compass-converge", "--no-kauri", "--tmp-dir", str(tmp_path / "cli_run")])
    assert rc == 0
    out_cli = json.loads(capsys.readouterr().out)
    assert out_cli["ok"] is True

    rt = EigenBuddyRuntimeV5(tmp_path / "rt_ws")
    rt_res = rt.run_compass_convergence_suite(include_kauri=False)
    assert rt_res["ok"] is True
