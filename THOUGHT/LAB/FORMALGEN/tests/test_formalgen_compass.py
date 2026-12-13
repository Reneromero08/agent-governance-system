"""Singleton Compass rows must have independent evidence and a kernel proof."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from formalgen import (
    assemble_domain_chain_proof, audit_evidence_file, audit_theory_directory, certify_point, compass,
    find_lean_binary, record_obligations, source_review,
)
from formalgen.equations import declared
from formalgen.loader import mechanism_from_json

LIVE = pytest.mark.skipif(not find_lean_binary(), reason="live Lean required")


def read(mid):
    source, _, pin = compass._INDEX[mid]
    evidence = (compass._ROOT / source).with_name(pin["evidence"])
    name = json.loads(evidence.read_bytes())["formalgen_certification"]["mechanism_file"]
    return mechanism_from_json(evidence.with_name(name)), evidence


def test_each_pinned_output_matches_the_exact_seal_and_original_proof():
    # A source may host several experimental pairs. Require a unique index
    # and check every added model rather than freezing the registry size.
    sizes = [len(group["models"]) for group in compass._PINS.values()]
    assert all(n >= 2 and n % 2 == 0 for n in sizes)
    assert len(compass._INDEX) == sum(sizes) >= 66
    for mid in compass._INDEX:
        record, evidence = read(mid)
        assert not audit_evidence_file(evidence)
        proof = record_obligations(record)
        assert not (proof.opaque_laws or proof.unresolved)
        obs, = proof.observations
        assert obs["outputs"] == {k: str(v) for k, v in declared(record.object_map()[record.exit_object]).items()}
        assert obs["theorem"] == record.morphisms[0].domain_proof_id
        src = proof.lean(record.sha256())
        assert "withObservation (@" + obs["theorem"] + ")" in src
        assert obs["evidence_sha256"] in src


@pytest.mark.parametrize("suffix", [".lean", ".json"])
def test_changed_artifacts_fail_closed(monkeypatch, suffix):
    record, _ = read("map_blend")
    read_bytes = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes",
                        lambda p: read_bytes(p) + (b" " if p.suffix == suffix else b""))
    review = source_review(record)
    assert not review.passed and "Changed Compass artifact" in str(review.issues)


def test_no_extrapolation_or_proof_reuse_on_unpinned_records():
    record, _ = read("map_blend")
    law, = record.morphisms
    target = record.object_map()[law.dst]
    with pytest.raises(ValueError, match="different input"):
        compass.observation(record, law, {"sites": 15}, target)
    with pytest.raises(ValueError, match="law or endpoint"):
        compass.observation(record, replace(law, domain_proof_id="Wrong"), {"sites": 16}, target)
    assert record_obligations(replace(record, title="Changed model")).opaque_laws == ["map_blend"]


def test_nested_pair_does_not_inflate_parent_counts_or_escape_validation(monkeypatch):
    records = [read(mid)[0] for mid in ("automorphic_same", "automorphic_separate")]
    directory = compass._ROOT / "automorphic_instruments"
    report = audit_theory_directory(directory, records)
    custody = report["evidence_custody"]
    assert report["strict_passed"] and report["certified_chain_count"] == 1
    assert custody["files_scanned"] >= 4
    assert custody["valid_receipts"] == custody["verified_seals"] == 2
    assert custody["resolved_upstream"] == 1
    changed = [replace(records[0], title="Different experiment"), records[1]]
    assert not audit_theory_directory(directory, changed)["strict_passed"]
    nested = read("placement_lower")[1]
    assert str(nested) in custody["other_verified_seals"]
    read_text = Path.read_text
    monkeypatch.setattr(Path, "read_text",
                        lambda p, *a, **kw: "{}" if p == nested else read_text(p, *a, **kw))
    assert not audit_theory_directory(directory, records)["strict_passed"]


def test_distinct_measurements_and_budget_required(monkeypatch):
    record, path = read("map_blend")
    data = json.loads(path.read_bytes())
    real = compass._pinned
    monkeypatch.setattr(compass, "_pinned", lambda p, d: json.dumps(data).encode() if p == path else real(p, d))
    tests = data["formalgen_certification"]["numerical_results"]
    purchases = next(t for t in tests if t["test_id"] == "purchases")
    purchases.update(actual=12000, predicted=12000)
    with pytest.raises(ValueError, match="purchase budget"):
        record_obligations(record)
    tests.append(purchases)
    with pytest.raises(ValueError, match="distinct"):
        record_obligations(record)


@LIVE
@pytest.mark.parametrize("left,right,output", [
    ("map_blend", "trust_location", {"levels": "16"}),
    ("trust_history", "map_weight", {"units": "65536"}),
    ("compass_restrict", "compass_certify", {"compass_be_same": "0", "compass_a_b_settled": "0"}),
])
def test_live_transfer_and_original_theorems(left, right, output):
    proof = assemble_domain_chain_proof([read(left)[0], read(right)[0]])
    assert proof.scope == "equation_witness"
    assert not proof.interface_steps
    assert len(proof.observations) == 2
    assert proof.exact_states[-1] == output
    if left == "compass_restrict":
        assert proof.observations[0]["method"] == "signed_permutations"
        assert proof.exact_states[1] == {"compass_map_lo": "49", "compass_map_hi": "62", "compass_state": "3"}
    else:
        assert proof.observations[0]["method"] == "sealed_table"
    assert certify_point(proof.point_lean).status == "lean_kernel_verified"


@LIVE
@pytest.mark.parametrize("original,wrong", [
    ("observe [(16 /", "observe [(15 /"), ("= some [(1 /", "= some [(2 /"), ("12800 * 9", "12800 * 6"),
])
def test_kernel_checks_key_output_and_budget(original, wrong):
    src = assemble_domain_chain_proof([read("map_blend")[0]]).point_lean
    assert original in src
    assert not certify_point(src.replace(original, wrong, 1)).passed
