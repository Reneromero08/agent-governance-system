"""Strict verification tests for Adelic Catalytic Geometry (ACG) Bridge:
P1/T3 Four-Point Dictionary, P7/T8 Cross-Lane Defect Census, and P0/P8/P9
Entropy-Cone + Arakelov/Lipschitz Height Model.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m pytest -W error -q THOUGHT/LAB/EIGEN_HOLO/holo/tests/test_holo_v5_acg_bridge.py
MOONSHOT_BRANCH: holo_v5_acg_bridge
CORE_TARGET: P1/T3 four-point dictionary, P7/T8 defect census, P0/P8/P9 entropy-height two-channel audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: executable dictionaries, formal no-go witnesses, and two-channel HFS5 accounting
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from EIGEN_HOLO.holo.container import (
    HoloDriveV5,
    audit_holo_drive_entropy_and_height,
    buneman_four_point_defect,
    compute_arakelov_subspace_height,
    lipschitz_height_envelope,
    run_cross_lane_defect_census,
    run_entropy_primacy_and_two_channel_audit,
    run_four_point_dictionary,
    stella_octangula_split_decompose,
    verify_grain_pgl2_7_isomorphism,
)
from EIGEN_HOLO.holo.container.cli import run_cli


def test_p1_t3_four_point_dictionary_and_stella_octangula() -> None:
    res = run_four_point_dictionary(n_random_metrics=100, seed=20261224)
    assert res["t3_verdict"] == "SPLIT_RESULT_EXACT_CONE_BIJECTION_AND_SINGLE_STATE_NOGO"
    # Single-state deterministic NO-GO: all 16 pure tesseract states are trees
    ss = res["single_state_deterministic_nogo"]
    assert ss["n_pure_tesseract_states"] == 16
    assert ss["n_nontree_pure_states"] == 0
    assert ss["max_pure_buneman_defect"] == 0.0
    # 6-pair comparison exact 2B/2O biconditional across all 70 quadruples
    q6 = res["stella_octangula_6pair_quadruples"]
    assert q6["total_quadruples"] == 70
    assert q6["balanced_2B_2O_nontree"] == "36/36"
    assert q6["unbalanced_nontree"] == "0/34"
    assert q6["exact_2B_2O_biconditional_holds"] is True
    # Metric-cone MET_4 = CUT_4 exact canonical Bandelt-Dress split bijection
    cone = res["met4_cut4_cone_bijection"]
    assert cone["cut_matrix_rank"] == 6
    assert cone["random_met4_verified"] == "100/100"
    assert cone["pure_orange_mixture_is_tree"] is True
    eu = cone["euclidean_square"]
    assert eu["all_nonnegative"] is True
    assert eu["defect_formula_exact"] is True
    assert abs(eu["buneman_defect_direct"] - 2.0 * (math.sqrt(2.0) - 1.0)) < 1e-9


def test_p7_t8_grain_pgl2_7_isomorphism_and_defect_census() -> None:
    grain = verify_grain_pgl2_7_isomorphism()
    assert grain["n_essential_disjoint_cubes"] == 8
    assert grain["n_explicitly_conjugate_to_pgl2_7"] == 8
    assert grain["group_order"] == 336
    assert grain["all_sharply_3_transitive"] is True
    assert grain["all_2_transitive_56_of_56"] is True
    assert grain["all_forbid_every_nonzero_xor_shift"] is True
    assert grain["cross_ratio_quadruple_orbits"] == {2: 336, 3: 336, 4: 336, 5: 336, 6: 336}

    census = run_cross_lane_defect_census(seed=20261224)
    assert census["n_objects_audited"] == 8
    assert census["n_distinct_mathematical_classes"] == 4
    cob = census["coboundary_and_det_checks"]
    assert cob["coordinate_repair_1prod_distinct_rows"] == 4
    assert cob["coordinate_repair_2prod_distinct_rows"] == 16
    assert cob["primon_2cube_outsider_err"] < 1e-12
    assert cob["primon_2cube_in_menu_cancel_residual"] < 1e-12
    assert cob["catos_m2_even_2cube_t4_exact"] is True
    assert cob["catos_m2_odd_t3_exact"] is True
    statuses = {r["pair"]: r["status"] for r in census["pairwise_relations"]}
    assert statuses[("seed_buneman_4pt", "grain_pgl2_7_cross_ratio")] == "PROVED_NOGO"
    assert statuses[("coordinate_repair_coboundary", "primon_mobius_cube")] == "EXACT_FUNCTORIAL_MATCH"


def test_p0_p8_p9_entropy_primacy_and_non_collapsing_two_channel_model() -> None:
    res = run_entropy_primacy_and_two_channel_audit(seed=20261224)
    assert res["t9_verdict"] == "STRUCTURED_ENTROPY_PRIMACY_CONFIRMED_NAIVE_REDUCTION_FALSIFIED"
    assert len(res["lean_437_entropy_crosswalk"]) == 7

    c1 = res["channel_1_entropy_cone"]
    assert c1["norm_one_sq_u16_exact"] is True
    assert c1["balanced_bijection_invariance_err"] < 1e-12
    assert c1["independent_additivity_err"] < 1e-12
    assert c1["non_cancellation_witness"]["cone_add_non_cancelling_verified"] is True
    assert c1["cheeger_hiding_witness"]["rare_holds"] is True
    assert c1["cheeger_hiding_witness"]["cheeger_inequality_holds"] is True

    c2 = res["channel_2_arakelov_lipschitz_height"]
    assert c2["scale_invariance_exact"] is True
    assert c2["gl_change_of_basis_2d_exact"] is True
    assert c2["non_collapse_witness_A_info_point"]["height_ne_entropy_proved"] is True
    assert c2["non_collapse_witness_B_same_entropy_diff_height"]["height_not_function_of_entropy_proved"] is True
    hom = c2["homogeneity_degree_separation"]
    assert abs(hom["entropy_ratio_t_sq"] - 9.0) < 1e-9
    assert abs(hom["lipschitz_height_ratio_t"] - 3.0) < 1e-9
    assert hom["lipschitz_upper_bound_holds"] is True
    assert hom["concave_in_lambda"] is True
    pf = c2["prime_congruence_product_formula"]
    assert pf["product_formula_holds"] is True
    assert pf["tightness_slack"] < 0.5
    assert c2["submodularity_sweep"]["passed"] == "20/20"

    cat = res["reversible_catalytic_dual_channel"]
    assert cat["exact_sha256_restored"] is True
    assert cat["tape_entropy_drift"] < 1e-12
    assert cat["tape_height_drift"] < 1e-12
    assert cat["multiplicative_catalyst_cancellation_verified"] is True


def test_holo_drive_dual_channel_audit_and_cli(tmp_path: Path, capsys) -> None:
    p = tmp_path / "dual_channel.holo"
    drv = HoloDriveV5.create(p, note="acg dual-channel test")
    try:
        # Layer 1: coordinate/axis-aligned identity block (low Arakelov height)
        eye_block = np.zeros((16, 16), dtype=np.float32)
        for i in range(16):
            eye_block[i, i] = 1.0
        drv.put_tensor("coord_identity", eye_block)
        # Layer 2: dense skewed pseudo-random weights (high entropy AND high Arakelov height)
        rng = np.random.default_rng(77)
        dense = rng.normal(0.0, 1.0, size=(16, 16)).astype(np.float32)
        drv.put_tensor("dense_skewed", dense)
        drv.commit(note="two test layers")
    finally:
        drv.close()

    aud = audit_holo_drive_entropy_and_height(p)
    assert aud["n_layers_audited"] == 2
    assert aud["layers"]["coord_identity"]["channel2_arakelov_subspace_height"] == 0.0
    assert aud["layers"]["dense_skewed"]["channel2_arakelov_subspace_height"] > 10.0
    assert aud["layers"]["dense_skewed"]["channel1_shannon_entropy_nats"] > (
        aud["layers"]["coord_identity"]["channel1_shannon_entropy_nats"]
    )

    # CLI smoke checks
    assert run_cli(["acg-census"]) == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["n_objects_audited"] == 8

    assert run_cli(["entropy-height-audit", str(p)]) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["holo_drive_dual_channel_audit"]["n_layers_audited"] == 2
