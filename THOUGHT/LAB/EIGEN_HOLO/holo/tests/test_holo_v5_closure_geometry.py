"""test_holo_v5_closure_geometry.py - Strict -W error tests for Phase 13:
  1. Independent verification of DeepSeek ADELIC-20261225012106 on M_4(F_2) Stella Octangula,
     exact Closure-Max-Entropy Extremality Theorem (Omega(P) - Omega(Q1) == +2 D_KL),
     and exact Amari IPF multi-order decomposition (76.8% E2 + 23.2% E3 + 0% k>=4).
  2. Read-only CatOS v4.33 m=5 Sym_5(F_2) basin geometry monotonicity (3/141 > 5/141 >> rnd;
     8/141 > 11/141 >> rnd on G_geom and closure tightness).
  3. Real archived Primon L-function exact closure-conditioned null + finite-sample MC control
     AND catalytic T5 continuous hidden-marginal leakage meter.
  4. 3-Axis ACG telemetry in holo xray HTML, holo doctor --acg, and CLI commands.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from EIGEN_HOLO.holo.container import (
    HoloDriveV5,
    audit_catos_v433_m5_basins_geometry,
    audit_holo_drive_three_axis_acg,
    generate_xray_html,
    run_holo_doctor,
    run_primon_closure_conditioned_audit,
    run_t5_closure_geometry_decomposition,
    verify_stella_parity_control_and_amari_decomposition,
)
from EIGEN_HOLO.holo.container.cli import run_cli


def test_stella_m4_deepseek_parity_control_and_amari_e3_exact() -> None:
    res = verify_stella_parity_control_and_amari_decomposition(max_amari_order=5)
    assert res["n_matrices_enumerated"] == 65536
    assert res["all_8_marginals_identical"] is True
    assert res["odd_parity_fraction"] == 1.0
    assert res["weight_histogram"] == {1: 23952, 3: 35408, 5: 6064, 7: 112}
    assert res["deepseek_adelic_20261225012106_confirmed"] is True
    assert abs(res["stella_exact"]["O_info_bits"] - (-5.1063301468)) < 1e-8
    assert abs(res["parity_conditioned_bernoulli_baseline"]["O_info_bits"] - (-5.1218278844)) < 1e-8
    assert res["parity_conditioned_bernoulli_baseline"]["ipf_vs_analytic_linf_diff"] < 1e-12
    assert abs(res["ratio_abs_omega_parity_over_stella"] - 1.003035) < 1e-5

    ext = res["extremality_theorem"]
    assert ext["exact"] is True
    assert ext["residual"] < 1e-12
    assert abs(ext["G_geom_bits"] - 0.0077488688) < 1e-8

    am = res["amari_multi_order_decomposition"]
    assert am["pythagorean_exact"] is True
    assert am["exact_in_E3_odd_family"] is True
    assert am["exact_3body_sufficient_statistic_linf"] < 1e-11
    assert abs(am["fraction_of_G_geom_by_order"][2] - 0.767929) < 1e-4
    assert abs(am["fraction_of_G_geom_by_order"][3] - 0.232071) < 1e-4
    assert am["delta_kl_by_order_bits"][4] < 1e-9
    assert am["delta_kl_by_order_bits"][5] < 1e-9

    dels = res["delsarte_pairwise_covariance_split"]
    assert dels["n_rank4_pairs"] == 12
    assert dels["n_rank3_pairs"] == 16
    assert dels["delsarte_rank4_strictly_more_negative"] is True


def test_catos_v433_m5_basins_monotonic_g_geom() -> None:
    res = audit_catos_v433_m5_basins_geometry(seed=20261225)
    assert res["n_sym5_matrices_enumerated"] == 32768
    assert res["all_opt_basins_exceed_random_closure_tightness"] is True
    assert res["all_opt_basins_exceed_random_G_geom"] is True
    assert res["strict_monotonic_G_geom_with_lower_violations"] is True

    by_name = {b["basin_name"]: b for b in res["basins"]}
    # New v4.33 m=5 T=12 record (8/141) has dramatically higher G_geom and closure tightness
    assert by_name["T_12_arm_c_annealed"]["G_geom_beyond_parity_bits"] > 1.0
    assert by_name["T_12_arm_c_annealed"]["closure_tightness_DTC_over_H"] > 0.30
    assert by_name["T_10_arm_b_fast"]["G_geom_beyond_parity_bits"] > 0.25


def test_primon_closure_conditioned_and_t5_hidden_leakage_meter() -> None:
    prim = run_primon_closure_conditioned_audit(n_mc=60, seed=20261225)
    assert prim["n_in_menu_cubes"] == 272
    assert prim["n_outsider13_cubes"] == 85
    m3 = prim["by_M_bins"][3]
    # Continuous closure null is MORE negative than real (confirming extremality theorem!)
    # while real joint entropy drops significantly below continuous closure null
    assert m3["continuous_binned_audit"]["continuous_closure_null_O_info_mean"] < m3["continuous_binned_audit"]["real_in_menu_O_info_bits"]
    assert m3["continuous_binned_audit"]["z_H_vs_continuous_closure_null"] < -2.5
    # Exact discrete modular closure + finite-sample bias-controlled G_geom
    dm3 = m3["exact_discrete_mod_closure_amari"]
    assert dm3["extremality_theorem_exact"] is True
    assert dm3["extremality_theorem_residual"] < 1e-11
    assert dm3["G_geom_bits"] > 0.20
    assert dm3["amari_fraction_of_G_geom_by_order"][2] > 0.99
    assert dm3["z_G_geom_beyond_closure_and_finite_sample_bias"] > 6.0
    assert dm3["significant_beyond_closure_geometry"] is True

    t5 = run_t5_closure_geometry_decomposition()
    assert t5["all_t5_extremality_checks_passed"] is True
    assert t5["nonlinear_treeeval_catalytic_register"]["ideal_charged_nonuniform_output_still_zero_G_geom"] is True
    r75 = t5["tensor_workspace_4var_hidden_leakage_meter"][1]
    assert r75["all_4_marginals_uniform_half"] is True
    assert abs(r75["G_geom_hidden_leakage_bits"] - 0.1887218755) < 1e-8
    assert abs((r75["P_O_info_bits"] - r75["Q1_O_info_bits"]) - 2.0 * r75["G_geom_hidden_leakage_bits"]) < 1e-9


def test_three_axis_acg_xray_doctor_and_cli(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(20261225)
    holo_p = tmp_path / "three_axis_sample.holo"
    drv = HoloDriveV5.create(holo_p, note="Phase 13 3-axis ACG sample drive")
    try:
        # Structured correlated tensor (high G_geom) + independent Gaussian tensor (low G_geom)
        base_col = rng.standard_normal((32, 1)).astype(np.float32)
        corr_w = np.hstack([base_col + 0.15 * rng.standard_normal((32, 1)).astype(np.float32) for _ in range(16)])
        indep_w = rng.standard_normal((32, 16)).astype(np.float32)
        drv.put_tensor("layer0.correlated", corr_w)
        drv.put_tensor("layer1.independent", indep_w)
        drv.commit(note="sealed 3-axis test layers")
    finally:
        drv.close()

    tri = audit_holo_drive_three_axis_acg(holo_p, max_tensors=8)
    assert tri["n_layers_audited"] == 2
    assert tri["layers"]["layer0.correlated"]["axis2_G_geom_bits"] > tri["layers"]["layer1.independent"]["axis2_G_geom_bits"]

    html_p = tmp_path / "xray_3axis.html"
    xres = generate_xray_html(holo_p, html_p, full_audit=True)
    assert xres["ok"] is True
    assert xres["acg_three_axis_layers"] == 2
    html_text = html_p.read_text(encoding="utf-8")
    assert "3-Axis ACG Telemetry Audit" in html_text
    assert "Axis 2: G_geom" in html_text

    doc = run_holo_doctor(tmp_path, verify_files=True, audit_acg_channels=True)
    assert doc["ok"] is True
    summary = doc["acg_dual_channel_summaries"]["three_axis_sample.holo"]
    assert "mean_axis1_closure_tightness" in summary
    assert "mean_axis2_g_geom_bits" in summary
    assert summary["mean_axis2_g_geom_bits"] > 0.0

    # CLI smoke test for acg-3axis and closure-audit
    rc1 = run_cli(["acg-3axis", str(holo_p)])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["n_layers_audited"] == 2

    rc2 = run_cli(["closure-audit", "--n-mc", "20"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["stella_m4_verification_and_amari"]["deepseek_adelic_20261225012106_confirmed"] is True
    assert out2["t5_closure_geometry_meter"]["all_t5_extremality_checks_passed"] is True
