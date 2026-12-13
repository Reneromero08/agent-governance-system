"""Replay of RH-01..04 into the zero-turn example of EH-02."""
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from formalgen import (assemble_domain_chain_proof, audit_evidence_file, certify_point,
                       find_lean_binary, record_obligations)
from formalgen.holtz import check_replay, measurements, winding
from formalgen.loader import mechanism_from_json

HERE = ROOT.parent / "CAT_CAS/active/riemann_holtz_2612"
FILES = sorted(HERE.glob("rh*.mechanism.json"))
RH = list(map(mechanism_from_json, FILES))
EH02 = mechanism_from_json(HERE.parent / "entropy_hardening/eh02_zero_puncture_functor.mechanism.json")
LIVE = pytest.mark.skipif(not find_lean_binary(), reason="live Lean required")


def test_measured_parameters_and_all_seals_match_the_recorded_inputs():
    parent = None
    assert len(RH) == 4
    for i, path in enumerate(FILES, 1):
        evidence = HERE / f"evidence_rh{i:02d}.json"
        data = json.loads(evidence.read_bytes())
        assert not audit_evidence_file(evidence)
        assert check_replay(path, data, i) == parent
        assert data["formalgen_certification"]["upstream_receipt_hash"] == (parent or "")
        parent = data["receipt"]["receipt_hash"]
        assert record_obligations(replace(RH[i-1], title="Other experiment")).opaque_laws


def test_missing_or_swapped_inputs_cannot_be_resealed(monkeypatch):
    data = json.loads((HERE / "evidence_rh04.json").read_bytes())
    rows = data["theorem_11_landau_and_eh02_bridge"]["right_half_strip_contours"]
    first = rows[0]["total_phase_rad"]
    rows[0]["total_phase_rad"] = rows[1]["total_phase_rad"]
    with pytest.raises(ValueError, match="registered measurements"):
        check_replay(FILES[3], data, 4)
    rows[0]["total_phase_rad"] = first
    read_text = Path.read_text
    monkeypatch.setattr(Path, "read_text",
                        lambda p, *a, **kw: "{}" if p.name == "evidence_rh02.json" else read_text(p, *a, **kw))
    with pytest.raises(ValueError, match="upstream RH-02"):
        check_replay(FILES[3], data, 4)


def test_no_rounding_a_distinct_twist_rate_into_the_witness():
    data = json.loads((HERE / "evidence_rh03.json").read_bytes())
    assert measurements(3, data)["good_count"] == 185
    data["lemma_31_large_sieve"]["mollifier_sweep_rows"][-1]["good_twist_survival_frac"] = 0.98
    with pytest.raises(ValueError, match="twist totals"):
        measurements(3, data)


def test_no_rounding_across_a_half_turn():
    assert winding({"total_phase_rad": Fraction("3.141592653589793")}, {}) is None
    negative = assemble_domain_chain_proof([EH02], initial_state={
        "total_phase_rad": -6.2831853, "puncture_radius": 0.25})
    assert negative.exact_states[-1] == {"winding_int": "-1"}


@LIVE
def test_zero_and_one_turn_paths_are_distinct():
    proof = assemble_domain_chain_proof([*RH, EH02])
    assert proof.scope == "equation_witness" and not proof.interface_steps
    assert any("estimate (A)" in s for s in proof.combined_assumptions)
    assert Fraction(proof.exact_states[2]["cutoff_err"]) == Fraction("2.6645352591003757e-15")
    assert Fraction(proof.exact_states[4]["pole_ratio"]) == Fraction("1.000023089")
    assert Fraction(proof.exact_states[6]["good_twist_frac"]) == Fraction("0.968586")
    assert Fraction(proof.exact_states[-2]["puncture_radius"]) == Fraction("0.06144")
    assert Fraction(proof.exact_states[-2]["total_phase_rad"]) == Fraction("3.985527e-16")
    assert proof.exact_states[-1] == {"winding_int": "0"}
    assert certify_point(proof.point_lean).status == "lean_kernel_verified"
    assert assemble_domain_chain_proof([EH02]).exact_states[-1] == {"winding_int": "1"}
    checks = record_obligations(EH02)
    assert len(checks.evaluated_laws) == 3 and not checks.opaque_laws
    assert certify_point(checks.lean(EH02.sha256())).status == "lean_kernel_verified"


@LIVE
@pytest.mark.parametrize("predicate,correct,wrong", [
    ("rhCutoff", "51 / 100", "52 / 100"),
    ("rhMellin", "1000023089 /", "1000000000 /"),
    ("rhTwist", "185 /", "184 /"),
    ("rhContour", "192 / 3125", "1 / 4"),
    ("eh02Winding", "(0 / 1 : Rat)", "(1 / 1 : Rat)"),
])
def test_kernel_rejects_incorrect_transfers(predicate, correct, wrong):
    source = assemble_domain_chain_proof([*RH, EH02]).point_lean
    line = next(s for s in source.splitlines() if s.startswith("theorem check_" + predicate + " :"))
    assert correct in line
    assert not certify_point(source.replace(line, line.replace(correct, wrong, 1))).passed
