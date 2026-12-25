"""test_hybrid_fusion_v4.py - Strict -W error tests for Phase-22 Track 2:
Multi-Layer Reversible EigenBuddyV4 Literal Weight Compiler (Arbitrary-Length Global
Parity + Non-Abelian Quaternion Q_8), Merkle .holo v5 Adapter Packing, Blind
Three-Channel Audit (Law III x Law IV x Q16 Restore), Strike-1 Gate-then-Barycenter
CAT(0) Specialist Consolidation, and Nested SpeculativeTapeSession Rollback.
"""
from __future__ import annotations

from EIGEN_HOLO.eigen_buddy.core.hybrid_fusion_v4 import (
    compile_and_verify_nonabelian_q8_eigenbuddy_v4,
    run_gauge_locked_extrapolation_and_q8_fusion_arena,
    run_multilayer_eigenbuddy_v4_fusion_arena,
)


def test_compiled_nonabelian_quaternion_q8_eigenbuddy_v4_zero_grad() -> None:
    res = compile_and_verify_nonabelian_q8_eigenbuddy_v4(
        seq_len=12,
        n_words=512,
        ood_tape_std=40.0,
        seed=20261225,
    )
    assert res["ok"] is True
    assert res["grad_steps"] == 0
    assert res["acc"] == 1.0
    assert res["commutator_ij_plus_ji_max_err"] < 1e-12
    assert res["max_restore_err"] == 0.0
    assert res["sha256_exact"] is True


def test_multilayer_eigenbuddy_v4_blind_3ch_holo_cat0_fusion_arena() -> None:
    res = run_multilayer_eigenbuddy_v4_fusion_arena(
        seeds=(20261225, 20261226),
        prefer_device="cpu",
    )
    assert res["ok"] is True

    # Compiled arbitrary-length global parity (0 grad steps, 100% across T=6, T=8, 8x-OOD T=12)
    cp = res["compiled_exact_parity"]
    assert cp["grad_steps"] == 0
    assert cp["T6"]["acc"] == 1.0 and cp["T6"]["max_restore_err"] == 0.0
    assert cp["zero_shot_T8"]["acc"] == 1.0 and cp["zero_shot_T8"]["max_restore_err"] == 0.0
    assert cp["ood8x_T12"]["acc"] == 1.0 and cp["ood8x_T12"]["max_restore_err"] == 0.0
    assert cp["ood8x_T12"]["sha256_exact"] is True

    # Compiled non-abelian Q_8 (0 grad steps)
    assert res["compiled_exact_nonabelian_q8"]["ok"] is True

    # Real multi-layer Adam reversible_grad=True specialists + .holo v5 + blind 3-channel gate + CAT(0)
    ms = res["multi_seed_summary"]
    assert ms["blind_3ch_correct"] == ms["blind_3ch_total"] == 14
    assert ms["blind_3ch_accuracy"] == 1.0
    assert ms["mean_gtb_virgin_T6_acc"] >= 0.95
    assert ms["mean_gtb_virgin_T6_acc"] > ms["mean_unfiltered_uniform_T6_acc"] + 0.30
    assert ms["ce_reduction_factor_vs_uniform"] >= 10.0
    assert ms["max_gtb_vs_oracle_abs_diff"] < 1e-12
    assert ms["max_clean_pool_zero_tax_abs_diff"] < 1e-12
    assert ms["all_q16_ood8x_and_nested_speculative_exact"] is True


def test_phase23_gauge_locked_extrapolation_t128_and_q8_fusion_retraction() -> None:
    res = run_gauge_locked_extrapolation_and_q8_fusion_arena(
        seeds=(20261225, 20261226),
        prefer_device="cpu",
    )
    assert res["ok"] is True

    pa = res["part_a_random_init_parity_t6_to_t128"]
    assert pa["mean_virgin_T6_acc"] == 1.0
    assert pa["mean_ood8x_T128_acc"] == 1.0
    assert pa["all_q16_ood8x_exact"] is True

    pb = res["part_b_nonabelian_q8_fusion_t5_to_t128"]
    assert pb["blind_4ch_correct"] == pb["blind_4ch_total"] == 14
    assert pb["blind_4ch_accuracy"] == 1.0
    assert pb["all_broken_q16_caught_exclusively_by_ch3"] is True
    assert pb["mean_init_miscalibrated_T12_acc"] < 0.30
    assert pb["mean_gtb_retract_T12_acc"] == 1.0
    assert pb["mean_gtb_retract_T64_acc"] == 1.0
    assert pb["mean_gtb_retract_T128_acc"] == 1.0
    assert pb["mean_gtb_retract_T12_acc"] > pb["mean_unfiltered_uniform_T12_acc"] + 0.70
    assert pb["ce_reduction_factor_vs_uniform"] >= 20.0
    assert pb["max_gtb_vs_oracle_abs_diff"] < 1e-12
    assert pb["max_clean_pool_zero_tax_abs_diff"] < 1e-12
    assert pb["all_q16_ood8x_and_nested_speculative_exact"] is True
