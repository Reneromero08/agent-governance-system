"""Regression tests for CW-01..CW-07 Lean point models, chains, and evidence seals."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

FORMALGEN_ROOT = Path(__file__).resolve().parents[1]
LAB_ROOT = FORMALGEN_ROOT.parent
CW_DIR = LAB_ROOT / "CAT_CAS" / "active" / "compass_wall_bridge"
if str(FORMALGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_ROOT))

import cli  # noqa: E402
from formalgen import audit_evidence_file  # noqa: E402
from formalgen.lean_certifier import find_lean_binary  # noqa: E402
from formalgen.loader import mechanism_from_json  # noqa: E402
from formalgen.pipeline import FormalGenPipeline  # noqa: E402

LIVE_LEAN = pytest.mark.skipif(
    find_lean_binary() is None,
    reason="Pinned Lean 4 binary unavailable",
)

CW_FILES = (
    "cw01_nonlinear_s5_palindrome_relay.mechanism.json",
    "cw02_dihedral_commutator_audit.mechanism.json",
    "cw03_wall2_quotient_killcheck.mechanism.json",
    "cw04_adaptive_catalytic_separations.mechanism.json",
    "cw05_1bit_ctime_element_distinctness.mechanism.json",
    "cw06_universal_t3_f2_sharpness.mechanism.json",
    "cw07_crt_vs_adversary_ctime_ed.mechanism.json",
)


@LIVE_LEAN
def test_cw01_to_cw07_register_as_live_equation_witnesses():
    pipe = FormalGenPipeline()
    for name in CW_FILES:
        mech = mechanism_from_json(CW_DIR / name)
        rec = pipe.register_mechanism(mech, require_equations=True)
        assert rec.accepted, (name, rec.to_dict())
        lc = rec.lean_certification
        assert lc["scope"] == "equation_witness"
        assert lc["point_status"] == "lean_kernel_verified"
        assert lc["opaque_laws"] == []
        assert lc["unresolved_conditions"] == []


@LIVE_LEAN
def test_cw_digest_binding_rejects_mutated_record():
    pipe = FormalGenPipeline()
    cw01 = mechanism_from_json(CW_DIR / CW_FILES[0])
    mutated = replace(cw01, title="Mutated CW-01 Title")
    rec = pipe.register_mechanism(mutated, require_equations=True)
    assert not rec.accepted
    assert rec.lean_certification["opaque_laws"] == ["lift_palindrome_relay_to_nonlinear_s5"]


@LIVE_LEAN
def test_cw_lean_predicates_reject_falsified_claims(tmp_path):
    lean_bin = find_lean_binary()
    assert lean_bin is not None
    base = (FORMALGEN_ROOT / "formalgen" / "WallBridgePoints.lean").read_text(encoding="utf-8")
    falsified = (
        ("bad_cw01", "cw01Relay 16 1 1 4 15 (4/25) 256 8 64"),
        ("bad_cw02", "cw02Dihedral 1 4 1 0 1 1 7 12825 8988"),
        ("bad_cw06", "cw06Universal 1 1 1 3 0 5 3 6 27264 22560"),
        ("bad_cw07", "cw07Adversary 1 (151/100) 1 1 (198/100) (151/100) 1 1 256 4 16 98"),
    )
    for label, prop in falsified:
        src = (
            base
            + f"\nnamespace FormalGen.Point\n"
            + f"theorem {label} : {prop} := by\n"
            + f"  unfold {prop.split()[0]}\n"
            + f"  decide +kernel\n"
            + f"end FormalGen.Point\n"
        )
        probe = tmp_path / f"{label}.lean"
        probe.write_text(src, encoding="utf-8")
        proc = subprocess.run([str(lean_bin), str(probe)], capture_output=True, text=True, timeout=60)
        assert proc.returncode != 0, f"Falsified claim {label} unexpectedly passed Lean"


@LIVE_LEAN
def test_cw_multihop_chains_certify_with_transferred_values():
    mechs, _, failures = cli._collect_mechanisms()
    assert not failures
    by_id = {m.mechanism_id: m for m in mechs}
    chains = (
        (
            "blind_fold",
            "blind_resolve",
            "cat_cas_cw01_nonlinear_s5_palindrome_relay",
            "cat_cas_cw04_adaptive_catalytic_separations",
            "cat_cas_cw05_1bit_ctime_element_distinctness",
            "cat_cas_cw07_crt_vs_adversary_ctime_ed",
        ),
        (
            "blind_fold",
            "instrument_relay",
            "cat_cas_cw01_nonlinear_s5_palindrome_relay",
            "cat_cas_cw02_dihedral_commutator_audit",
            "cat_cas_cw03_wall2_quotient_killcheck",
        ),
        (
            "blind_fold",
            "blind_resolve",
            "cat_cas_cw01_nonlinear_s5_palindrome_relay",
            "cat_cas_cw04_adaptive_catalytic_separations",
            "cat_cas_cw06_universal_t3_f2_sharpness",
        ),
    )
    pipe = FormalGenPipeline()
    for mid in sorted({m for chain in chains for m in chain}):
        assert pipe.register_mechanism(by_id[mid], require_equations=True).accepted

    r_cw07 = pipe.certify_chain(chains[0], require_equations=True)
    assert r_cw07["certified"] and r_cw07["equation_witness_verified"] and not r_cw07["receipt_errors"]
    assert r_cw07["computed_output"]["rand_on_adversary_time_exponent"] == "151/100"
    assert r_cw07["computed_output"]["eisenstein_d2_gap"] == "0"

    r_cw03 = pipe.certify_chain(chains[1], require_equations=True)
    assert r_cw03["certified"] and r_cw03["equation_witness_verified"] and not r_cw03["receipt_errors"]
    assert r_cw03["computed_output"]["abelian_collapse_ratio"] == "1/64"

    r_cw06 = pipe.certify_chain(chains[2], require_equations=True)
    assert r_cw06["certified"] and r_cw06["equation_witness_verified"] and not r_cw06["receipt_errors"]
    assert r_cw06["computed_output"]["and3_hybrid_avg_calls"] == "7/2"


@LIVE_LEAN
def test_cw_evidence_seals_verify_live_with_intact_upstream_dag():
    hashes = {}
    for idx in range(1, 8):
        path = CW_DIR / f"evidence_cw0{idx}.json"
        errors = audit_evidence_file(path, verify_lean=True)
        assert errors == [], (path.name, errors)
        data = json.loads(path.read_text(encoding="utf-8"))
        hashes[f"cw0{idx}"] = data["receipt"]["receipt_hash"]

    expected_parents = {
        "cw01": "",
        "cw02": hashes["cw01"],
        "cw03": hashes["cw02"],
        "cw04": hashes["cw01"],
        "cw05": hashes["cw04"],
        "cw06": hashes["cw04"],
        "cw07": hashes["cw05"],
    }
    for key, parent in expected_parents.items():
        data = json.loads((CW_DIR / f"evidence_{key}.json").read_text(encoding="utf-8"))
        assert data["formalgen_certification"]["upstream_receipt_hash"] == parent
