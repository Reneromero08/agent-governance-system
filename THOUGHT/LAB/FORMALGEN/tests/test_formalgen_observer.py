"""The combined observer screen has two independent sources of entropy."""
from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from formalgen import (
    CompositionalGraph, assemble_domain_chain_proof, audit_evidence_file,
    certify_point, find_lean_binary, record_obligations,
)
from formalgen.loader import mechanism_from_json

HERE = ROOT.parent / "CAT_CAS/active/entropy_hardening"
PATH = HERE / "grok_ads_catalysis_screen.mechanism.json"
SCREEN = mechanism_from_json(PATH)
LIVE = pytest.mark.skipif(not find_lean_binary(), reason="live Lean required")


def test_observer_requires_both_physical_guards():
    for h, s in [(4, -4), (6, 0), (6, 1), (7, -4)]:
        with pytest.raises(ValueError):
            assemble_domain_chain_proof([SCREEN], initial_state={"H_min_C_bits": h, "S_A_given_B_bits": s})
    p = assemble_domain_chain_proof([SCREEN], initial_state={"H_min_C_bits": 6, "S_A_given_B_bits": -2})
    assert p.scope == "interface_witness"
    assert "quantum_catalytic_observer_embedding" in p.opaque_laws
    assert record_obligations(replace(SCREEN, title="different")).opaque_laws


def test_observer_audits_the_source_measurements():
    path = HERE / "grok_ads_catalysis_screen.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    sealed = HERE / "evidence_grok_screen.json"
    assert not audit_evidence_file(sealed)
    assert driver.verify_prior_receipts() == json.loads(sealed.read_bytes())["verified_lab_receipts"]
    evidence = {i: json.loads((HERE / f"evidence_eh{i:02d}.json").read_bytes()) for i in range(1, 8)}
    evidence[2]["universal_noise_survival"][1]["catalytic_tape_survival"] = 0.9
    with pytest.raises(ValueError, match="readout"):
        driver.check_measured_inputs(json.loads(PATH.read_bytes()), evidence)


@LIVE
def test_all_observer_paths_distinguish_independent_entropy_from_incoming_tape():
    eh01, eh03, eh04 = [mechanism_from_json(next(HERE.glob(f"eh{n:02d}*mechanism.json"))) for n in (1, 3, 4)]
    q25 = mechanism_from_json(ROOT.parent / "FORMULA/active/v2_3/q25_sigma/q25_sigma.mechanism.json")
    records = [eh01, eh03, eh04, q25, SCREEN]
    index = {m.mechanism_id: m for m in records}
    graph = CompositionalGraph(records).enumerate_certified_chains(max_length=5, include_paths=True)
    paths = [p["mechanisms"] for p in graph["screened_paths"] if p["mechanisms"][-1] == SCREEN.mechanism_id]
    assert len(paths) == 6 and not graph["truncated"]
    for ids in paths:
        proof = assemble_domain_chain_proof([index[k] for k in ids])
        assert proof.scope == "equation_witness"
        assert proof.exact_states[-3] == {"H_min_C_bits": "6", "S_A_given_B_bits": "-4"}
        assert proof.exact_states[-1] == {"Q_unitary_J": "0", "winding_survival_prob": "1"}
        assert any("independent input" in assumption for assumption in proof.combined_assumptions)
        assert certify_point(proof.point_lean).passed
    for chain in ([eh04, SCREEN], [q25, SCREEN], [eh04, q25, SCREEN]):
        with pytest.raises(ValueError, match="individual_bound_conflict"):
            assemble_domain_chain_proof(chain)


@LIVE
@pytest.mark.parametrize("name,old,wrong", [
    ("observerPoint", "(-4 / 1 : Rat)", "(0 / 1 : Rat)"),
    ("observerPoint", "(6 / 1 : Rat)", "(4 / 1 : Rat)"),
    ("readoutPoint", "(600 / 1 : Rat)", "(599 / 1 : Rat)"),
    ("readoutPoint", "28709789 /", "28709788 /"),
])
def test_observer_kernel_rejects_mutated_example(name, old, wrong):
    src = assemble_domain_chain_proof([SCREEN]).point_lean
    claim = next(s for s in src.splitlines() if s.startswith("theorem check_" + name + " :"))
    assert old in claim
    assert not certify_point(src.replace(claim, claim.replace(old, wrong, 1))).passed
