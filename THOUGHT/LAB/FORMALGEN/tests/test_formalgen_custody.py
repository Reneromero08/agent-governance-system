"""Real receipts and exact hash wires in the small, synthetic custody run."""
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from corpus.lab_mechanisms import get_mechanism_by_id as get
from formalgen import assemble_domain_chain_proof, certify_point, custody, find_lean_binary, record_obligations
from formalgen.loader import mechanism_from_json

TAPE, HOLO, BUNDLE = map(get, ("cat_cas_xor_tape", "holo_borrow_return", "cat_chat_bundle_attest"))
EXAMPLE = mechanism_from_json(ROOT / "corpus/examples/cat_cas_xor_tape.mechanism.json")
LIVE = pytest.mark.skipif(not find_lean_binary(), reason="live Lean required")


def test_exact_digests_survive_every_hop():
    assert replace(TAPE, mechanism_id=EXAMPLE.mechanism_id) == EXAMPLE
    parent, raw = custody.tape()
    child, fingerprint, size = custody.session()
    assert len(raw) == 256 and size == 64 and fingerprint == sha256(raw[:64]).hexdigest()
    assert parent != child
    proof = assemble_domain_chain_proof([TAPE, HOLO, BUNDLE])
    a, b = proof.exact_transfers
    assert a["r:borrow_fraction"] == "1/4" and b["r:message_count"] == "42"
    for transfer, expected in ((a, parent), (b, child)):
        ratio = Fraction(transfer["d:catalytic_receipt_hash"])
        assert ratio * 2**256 == int(expected, 16)
        assert Fraction(float(ratio)) != ratio
    assert len(record_obligations(HOLO).evaluated_laws) == 3
    assert record_obligations(replace(TAPE, title="other")).opaque_laws
    with pytest.raises(ValueError, match="unknown receipt parent"):
        assemble_domain_chain_proof([BUNDLE], initial_state={"message_count": 42, "catalytic_receipt_hash": 0.5})


def test_cat_chat_checks_real_signatures_and_rejects_substitution(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT.parent / "AGENTS/cat_chat"))
    from catalytic_chat.attestation import AttestationError, verify_receipt_bytes

    parent = custody.tape()[0]
    manifest = custody.signed_bundle(parent, 42)
    verify_receipt_bytes(custody._canonical(manifest), manifest["attestation"])
    with pytest.raises(ValueError, match="identity, parent"):
        custody.verify_bundle(manifest, custody.session()[0], 42)
    manifest["messages"][0]["text"] += " changed"
    with pytest.raises(ValueError, match="Invalid bundle signature"):
        custody.verify_bundle(manifest, parent, 42)
    with pytest.raises(AttestationError):
        verify_receipt_bytes(custody._canonical(manifest), manifest["attestation"])


@LIVE
def test_seven_custody_chains_and_both_borrow_routes():
    outputs = set()
    groups = [[HOLO, BUNDLE]]
    for model in (TAPE, EXAMPLE):
        groups.extend([[model, HOLO], [model, BUNDLE], [model, HOLO, BUNDLE]])
    for group in groups:
        proof = assemble_domain_chain_proof(group)
        assert proof.scope == "equation_witness" and not proof.opaque_steps
        assert certify_point(proof.point_lean).status == "lean_kernel_verified"
        if group[-1] == BUNDLE:
            outputs.add(proof.exact_states[-1]["bundle_receipt"])
    assert len(outputs) == 2
    assert certify_point(record_obligations(HOLO).lean(HOLO.sha256())).status == "lean_kernel_verified"


@LIVE
def test_kernel_rejects_changed_digest_and_slice_size():
    source = assemble_domain_chain_proof([TAPE, HOLO, BUNDLE]).point_lean
    for value, wrong in ((custody.tape()[0], "0" * 64), ("256 * fraction", "512 * fraction")):
        assert value in source
        assert not certify_point(source.replace(value, wrong, 1)).passed
