"""Orchestration failures use synthetic data. Saved custody is checked separately."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from _lib.verification.formalgen import _audit_pair, verify_pair
from FORMALGEN import formalgen as fg
from FORMALGEN.formalgen import loader


def test_saved_pair_custody_only():
    root = Path(__file__).resolve().parents[2] / "CAT_CAS/active/birth_of_a_compass/studies/inquiry/active_inquiry"
    names = ["span", "separates"]
    files = [root / f"inquiry_{s}.mechanism.json" for s in names]
    receipts = [(root / f"evidence_{s}.json").read_bytes() for s in names]
    mechanisms = [loader.mechanism_from_json(p) for p in files]
    assert _audit_pair(root, files, mechanisms, receipts)["strict_passed"] is True
    with pytest.raises(ValueError, match="binding"):
        _audit_pair(root, files, mechanisms, receipts[::-1])


@pytest.mark.parametrize("case", ["ok", "proof", "bridge", "seal", "mismatch", "stale",
                                  "chain", "count", "strict", "parent", "extra", "alias"])
def test_verification_fails_closed(tmp_path, monkeypatch, case):
    calls = []
    bindings = [("a", "a.mechanism.json"), ("b", "b.mechanism.json")]
    status = "lean_kernel_verified"
    receipts = []
    encode = lambda obj: json.dumps(obj).encode()
    for name, file in bindings:
        (tmp_path / file).write_bytes(b"{}")
        parent = "" if name == "a" or case == "parent" else "a" * 64
        cert = dict(mechanism_file=file, mechanism_id=name, upstream_receipt_hash=parent,
                    accepted=True, lean_status=status)
        obj = dict(receipt=dict(receipt_hash=name * 64), formalgen_certification=cert)
        (tmp_path / f"evidence_{name}.json").write_bytes(encode(obj))
        receipts.append(obj)

    def proof():
        calls.append("proof")
        return dict(status="unknown" if case == "proof" else status)

    def bridge(ms):
        calls.append("bridge")
        return dict(kernel=status, exact_rational=case != "bridge")

    def replay():
        calls.append("replay")
        return 17

    def seal(data, mechanisms, direct, connection):
        calls.append("seal")
        assert data == 17 and len(mechanisms) == 2
        if case == "mismatch":
            receipts[1]["other"] = True
        if case == "seal":
            return receipts[:1]
        return receipts + receipts if case == "extra" else receipts

    def audit(root, ms):
        calls.append("audit")
        if case == "stale":
            (tmp_path / bindings[0][1]).write_bytes(b"changed")
        return dict(strict_passed=case != "strict", strict_failures=[],
                    certified_chain_count=True if case == "chain" else 1,
                    evidence_custody=dict(valid_receipts=1 if case == "count" else 2,
                                          invalid_receipts=[]))

    monkeypatch.setattr(fg, "audit_theory_directory", audit)
    monkeypatch.setattr(loader, "mechanism_from_json", lambda path: SimpleNamespace(mechanism_id=path.name[0]))
    if case == "alias":
        bindings[1] = bindings[0]
    def run():
        return verify_pair(tmp_path, bindings, proof=proof, bridge=bridge, replay=replay, seal=seal, encode=encode)
    if case == "ok":
        assert run()["strict_passed"] is True
        assert calls == ["proof", "bridge", "replay", "seal", "audit"]
    else:
        with pytest.raises(ValueError):
            run()
    if case in ("proof", "bridge", "alias"):
        assert "replay" not in calls
