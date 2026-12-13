"""Proof and measurement boundaries for the three learned-coordinate chains."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from formalgen import (assemble_domain_chain_proof, certify_point, compass, find_lean_binary,
                       source_review)
from formalgen.loader import mechanism_from_json


ROOT = compass._ROOT / "self_expanding_compass/learned_coordinates"
STUDIES = ("absolute", "relative", "switch")


def pair(study):
    return [mechanism_from_json(ROOT / f"eigen_{study}_{step}.mechanism.json")
            for step in ("edit", "transfer")]


@pytest.mark.parametrize("study,control,learned,available", [
    ("absolute", 152, 300, 960), ("relative", 204, 876, 960), ("switch", 172, 888, 980)
])
def test_bound_coordinate_receipt(study, control, learned, available):
    row = json.loads((ROOT / "transfer_chains.json").read_bytes())[study]
    proof = assemble_domain_chain_proof(pair(study))
    assert row["scope"] == proof.scope == "equation_witness"
    assert row["receipt"]["metadata"]["bound_certificate_sha256"] == proof.bound_certificate_sha256
    assert list(proof.observations) == row["observations"]
    assert [o["theorem"] for o in proof.observations] == ["Edit.undo", "Edit.preserves"]
    assert proof.exact_states[1] == proof.exact_states[2] == row["transferred"]
    assert len(proof.bindings[0]) == len(row["transferred"]) == 5
    assert row["computed_output"] == proof.exact_states[-1]
    output = {k: int(v) for k, v in row["computed_output"].items()}
    assert (output["fixed"], output["learned"], output["available"]) == (control, learned, available)
    assert output["gain"] == learned - control
    assert output["missed"] == available - learned and not output["false_splits"]


@pytest.mark.parametrize("name", [
    "Coordinate.lean", "switch_proposals.json", "independence.holo", "decorrelated.holo",
    "switched.holo", "switch_certificates.json", "switch_scores.json",
    "evidence_eigen_switch_transfer.json",
])
def test_changed_input_cannot_borrow_a_seal(name, monkeypatch):
    records = pair("switch")
    original = Path.read_bytes
    target = ROOT / name

    def changed(path):
        raw = original(path)
        if path != target:
            return raw
        if name == "switch_scores.json":
            data = json.loads(raw)
            data["groups"]["mixed"]["open"]["arms"]["learned"]["outcome"]["split"] += 1
            return json.dumps(data).encode()
        return raw + b" "

    monkeypatch.setattr(Path, "read_bytes", changed)
    review = source_review(records[1])
    assert not review.passed and "Changed Compass artifact" in str(review.issues)
    with pytest.raises(ValueError, match="Changed Compass artifact"):
        assemble_domain_chain_proof(records)


def test_only_within_cohort_transfers():
    for a in STUDIES:
        for b in STUDIES:
            if a != b:
                with pytest.raises(ValueError):
                    assemble_domain_chain_proof([pair(a)[0], pair(b)[1]])


@pytest.mark.skipif(not find_lean_binary(), reason="live Lean required")
def test_lean_checks_measured_gain():
    src = assemble_domain_chain_proof(pair("switch")).point_lean
    assert certify_point(src).status == "lean_kernel_verified"
    # Change the arithmetic alone while leaving the sealed table intact.
    changed = src.replace("(172 / 1 : Rat) + (716 / 1 : Rat)", "(172 / 1 : Rat) + (717 / 1 : Rat)")
    assert changed != src and not certify_point(changed).passed
