"""test_holo_v5_witness_compass.py - Strict -W error tests for Phase 14:
  1. Cross-dimension m=2..6 E_3 multi-body synergy & exact Amari truncation ladder
     (m=2 exact E_1, m=3 exact E_3 60.4%/39.6%/0%, m=4 exact E_3 76.8%/23.2%/0%,
     m=5 T=12 v4.34 4/141 exact 32768/32768 Sym_5(F_2) vs ~0.5 non-symmetric M_5 separation,
     and m=6 T=18 v4.34 113/493 beating random on E_3).
  2. Standardized HoloWitnessCartridge fail-closed seal/load/tamper/index API and
     E_3-weighted CAT(0) barycenter.
  3. Lean-ready exact zero-float rational certificates (m=2,3,4,5_sym5) and live
     EigenBuddyHoloAdapterBankV5 <-> .holo v5 <-> real CatOS m=5 specialist loop.
  4. Fail-closed CLI `holo closure-audit --strict`, `lean-cert`, `witness-index`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from EIGEN_HOLO.holo.container import (
    HoloIntegrityError,
    compute_e3_weighted_cat0_barycenter,
    export_lean_rational_extremality_cert,
    index_witness_cartridges,
    load_witness_cartridge,
    run_cross_dimension_m2_to_m6_e3_probe,
    run_live_eigenbuddy_catos_basin_loop,
    seal_witness_cartridge,
)
from EIGEN_HOLO.holo.container.cli import run_cli


def test_m2_m3_m4_exact_amari_truncation_and_m5_v434_sym5_separation() -> None:
    res = run_cross_dimension_m2_to_m6_e3_probe(seed=20261225)
    lad = res["exact_witnesses_amari_ladder"]

    # m=2 (t=4): exact E_1 parity max-ent
    am2 = lad["m2_t4_exact"]["exact_amari_on_odd_manifold"]
    assert am2["exact_amari_truncation_order"] == 1
    assert am2["exact_truncation_linf"] < 1e-12
    assert abs(am2["G_geom_bits"]) < 1e-12

    # m=3 (t=6 s6_m3): exact E_3 (60.4% E_2 + 39.6% E_3 + 0% k=4,5)
    am3 = lad["m3_t6_s6_exact"]["exact_amari_on_odd_manifold"]
    assert am3["exact_amari_truncation_order"] == 3
    assert am3["exact_truncation_linf"] < 1e-12
    assert abs(am3["fraction_of_G_geom_by_order"][2] - 0.603823) < 1e-4
    assert abs(am3["fraction_of_G_geom_by_order"][3] - 0.396177) < 1e-4
    assert am3["delta_kl_by_order_bits"][4] < 1e-9

    # m=4 (t=8 Stella v4.27): exact E_3 (76.8% E_2 + 23.2% E_3 + 0% k=4..7)
    am4 = lad["m4_t8_stella_exact"]["exact_amari_on_odd_manifold"]
    assert am4["exact_amari_truncation_order"] == 3
    assert am4["exact_truncation_linf"] < 1e-12

    # m=5 T=12 v4.34 4/141: exact 32768/32768 Sym_5(F_2) witness vs ~0.5 non-symmetric M_5 separation
    sep = res["m5_v434_4of141_sym5_vs_m5_separation"]
    assert sep["sym5_exact_32768_of_32768_odd_parity"] is True
    assert sep["sym5_t_even_upper_bound"] == 12
    assert sep["sym5_t_odd_upper_bound"] == 11
    assert sep["proves_sym5_vs_full_m5_plucker_separation"] is True

    assert res["m5_T12_v434_4of141_beats_random_on_e3_and_g_geom"] is True
    assert res["m6_T18_v434_113of493_beats_random_on_e3"] is True


def test_witness_cartridge_seal_load_tamper_and_e3_barycenter(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261225)
    c1 = tmp_path / "w1.holo"
    c2 = tmp_path / "w2.holo"
    inc1 = (rng.random((12, 15)) > 0.5).astype(np.float32)
    inc2 = (rng.random((12, 15)) > 0.5).astype(np.float32)
    inc3 = (rng.random((12, 15)) > 0.5).astype(np.float32)

    s1 = seal_witness_cartridge(
        c1,
        lane="catos",
        witness_id="w1_high_e3",
        codes_array=np.arange(12, dtype=np.uint64),
        incidence_matrix=inc1,
        compass_metrics={"T": 12, "compass_score": 4.2, "G_geom_beyond_parity_bits": 0.9, "E_cum3_3body": 0.002, "e3_cumulant_share": 0.25},
        lean_cert={"zero_sorry": True},
    )
    s2 = seal_witness_cartridge(
        c2,
        lane="primon",
        witness_id="w2_low_e3",
        codes_array=np.arange(12, dtype=np.uint64),
        incidence_matrix=inc2,
        compass_metrics={"T": 12, "compass_score": 1.1, "G_geom_beyond_parity_bits": 0.1, "E_cum3_3body": 0.0002, "e3_cumulant_share": 0.05},
    )
    assert s1["ok"] is True and s2["ok"] is True

    loaded = load_witness_cartridge(c1, full_audit=True)
    assert loaded["manifest"]["witness_id"] == "w1_high_e3"
    assert loaded["codes_u64"].shape == (12,)

    idx = index_witness_cartridges(tmp_path)
    assert idx["n_cartridges"] == 2
    assert idx["leaderboard"][0]["witness_id"] == "w1_high_e3"

    # Fail-closed 1-bit tamper rejection inside Merkle-sealed witness tensor payload
    from EIGEN_HOLO.holo.container import HoloDriveV5
    d_tmp, _ = HoloDriveV5.mount(c1, full_audit=False)
    try:
        tamper_off = int(d_tmp.tensors["witness.codes_u64"].block_ref.payload_off)
    finally:
        d_tmp.close()
    raw = bytearray(c1.read_bytes())
    raw[tamper_off] ^= 0x01
    c1.write_bytes(bytes(raw))
    with pytest.raises(HoloIntegrityError):
        load_witness_cartridge(c1, full_audit=True)

    # E_3-weighted CAT(0) barycenter prioritizes top-scoring basin cleanly
    bary = compute_e3_weighted_cat0_barycenter([inc1, inc2, inc3], [4.2, 1.1, 0.5], temperature=1.0)
    assert bary["top_basin_index"] == 0
    assert bary["e3_weighted_closer_to_top_basin"] is True
    assert bary["weights"][0] > bary["weights"][1] > bary["weights"][2]


def test_lean_rational_cert_and_live_eigenbuddy_catos_basin_loop(tmp_path: Path) -> None:
    lcert = export_lean_rational_extremality_cert()
    certs = lcert["exact_rational_witness_certs"]
    assert certs["m2_t4_exact"]["exact_100pct_odd_parity"] is True
    assert certs["m3_t6_s6_exact"]["exact_100pct_odd_parity"] is True
    assert certs["m4_t8_stella_v427"]["exact_100pct_odd_parity"] is True
    assert certs["m4_t8_stella_v427"]["marginal_p_rational"] == "315/1024"
    assert certs["m5_t12_sym5_exact_v434"]["exact_100pct_odd_parity"] is True
    assert certs["m5_t12_sym5_exact_v434"]["N_matrices"] == 32768
    assert "theorem closure_extremality_algebraic" in lcert["lean437_theorem_skeleton"]

    loop = run_live_eigenbuddy_catos_basin_loop(tmp_path / "eb_loop", seed=20261225)
    assert loop["witness_cartridge_index"]["n_cartridges"] == 3
    assert loop["eigenbuddy_holo_bank"]["fits_in_single_weight_matrix"] is True
    assert loop["eigenbuddy_holo_bank"]["illumination_cosine_100pct"] > 0.99999
    assert loop["cat0_consolidation"]["cat0_beats_all_seq_in_weight_space"] is True
    assert loop["cat0_consolidation"]["weight_space_worst_mse_reduction_pct"] > 15.0
    assert loop["cat0_consolidation"]["eigenbuddy_beats_random_move_selection"] is True


def test_cli_strict_closure_audit_and_witness_commands(tmp_path: Path, capsys) -> None:
    rc_strict = run_cli(["closure-audit", "--n-mc", "25", "--strict"])
    assert rc_strict == 0
    out_s = json.loads(capsys.readouterr().out)
    assert out_s["strict_anti_shortcut_gate"]["ok"] is True

    rc_lc = run_cli(["lean-cert"])
    assert rc_lc == 0
    out_l = json.loads(capsys.readouterr().out)
    assert out_l["exact_rational_witness_certs"]["m5_t12_sym5_exact_v434"]["exact_100pct_odd_parity"] is True

    rc_wi = run_cli(["witness-index", str(tmp_path)])
    assert rc_wi == 0
    assert json.loads(capsys.readouterr().out)["n_cartridges"] == 0
