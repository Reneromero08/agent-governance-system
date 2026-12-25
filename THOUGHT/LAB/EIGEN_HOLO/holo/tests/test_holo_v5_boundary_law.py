"""test_holo_v5_boundary_law.py - Strict -W error tests for Track 3 (Phases 16-17):
Unified Boundary-Crossing Law (30/30 pure zero-Mathlib Lean 4.37.1 theorems +
all 5 empirical falsifier/negative-control suites + live pure-NumPy CatOS v4.36
Sym_5 & Alt_6 cross-verification + Ed25519 proof-carrying seal).
"""
from __future__ import annotations

import json
from pathlib import Path

from EIGEN_HOLO.holo.container import (
    seal_boundary_law_proof_cartridge,
    verify_boundary_law_lean,
    verify_catos_v436_sym5_alt6_bridge,
)
from EIGEN_HOLO.holo.container.cli import run_cli


def test_boundary_law_lean_437_all_30_theorems_zero_warnings() -> None:
    res = verify_boundary_law_lean(run_compiler=True)
    assert res["ok"] is True
    assert res["non_ascii_bytes"] == 0
    assert res["zero_sorry"] is True
    assert res["zero_native_decide"] is True
    assert res["zero_bv_decide"] is True
    assert res["n_declared_theorems"] == 30
    if res["lean_executed"]:
        assert res["returncode"] == 0
        assert res["stderr_lines"] == []
        assert res["warning_count"] == 0
        assert res["n_axiom_reports"] == 30
        assert res["zero_sorryAx"] is True
        assert res["zero_nonstandard_axioms"] is True


def test_catos_v436_sym5_alt6_pure_numpy_bridge() -> None:
    br = verify_catos_v436_sym5_alt6_bridge()
    assert br["ok"] is True
    assert br["exact_integer_gibbs_strict_ok"] is True
    s5 = br["sym5_exhaustive_32768"]
    a6 = br["alt6_exhaustive_32768_pfaffian"]
    assert s5["failures"] == 0 and s5["total"] == 32768
    assert s5["exact_amari_truncation_order"] == 3
    assert s5["exact_truncation_linf"] <= 1e-13
    assert a6["failures"] == 0 and a6["total"] == 32768
    assert a6["exact_amari_truncation_order"] == 3
    assert a6["exact_truncation_linf"] <= 1e-13


def test_unified_boundary_law_all_five_laws_and_ed25519_seal(tmp_path: Path, capsys) -> None:
    out_holo = tmp_path / "unified_boundary_law_v5_signed.holo"
    sealed = seal_boundary_law_proof_cartridge(out_holo, run_lean=True, n_mc=30)
    assert sealed["ok"] is True
    assert sealed["signature_verified"] is True
    assert sealed["proof_bundle_verified"] is True
    assert sealed["proof_bundle"]["proof_id"] == "UnifiedBoundaryLawV5.all_30_theorems"
    assert out_holo.exists()

    laws = sealed["audit"]["laws"]
    assert laws["law1_parity_quadrature_obstruction"]["ok"] is True
    assert laws["law2_four_point_taxonomy_and_plucker"]["ok"] is True
    assert laws["law3_closure_extremality_and_catalytic_duality"]["ok"] is True
    assert laws["law3_closure_extremality_and_catalytic_duality"]["catos_v436_sym5_alt6_bridge"]["ok"] is True
    assert laws["law4_entropy_primacy_and_noncollapsing_height"]["ok"] is True
    assert laws["law5_cat0_nonassociativity_and_barycenter"]["ok"] is True
    assert sealed["audit"]["c_wall_0_to_4_crossed"] is False

    # CLI smoke test (`holo boundary-law --no-lean --seal-out ...` keeps test suite fast while exercising full CLI path)
    cli_out = tmp_path / "cli_boundary_law_signed.holo"
    rc = run_cli(["boundary-law", "--no-lean", "--n-mc", "25", "--seal-out", str(cli_out)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["signature_verified"] is True
    assert payload["proof_bundle_verified"] is True
