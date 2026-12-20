import json
import pytest

from _refactor import compass_auditors as audit


def test_snapshot_and_aliases():
    key = "THOUGHT/LAB/FORMALGEN/" + audit.AUDITOR
    sha = "0" * 64
    record = [{"before": {key: {"sha256": sha}}}, {"formalgen": sha}]
    assert audit.pins(record) == {audit.AUDITOR: sha}
    record.append({"auditor": "1" * 64})
    with pytest.raises(ValueError, match="conflicting"):
        audit.pins(record)


@pytest.mark.parametrize("bad", [{}, {"auditor": "unknown"}, {"formalgen": 1}])
def test_invalid_pin(bad):
    with pytest.raises(ValueError):
        audit.pins(bad)


def test_duplicate_key():
    with pytest.raises(ValueError, match="duplicate"):
        json.loads('{"auditor": 1, "auditor": 2}', object_pairs_hook=audit.unique_keys)


def test_no_mixing_versions():
    a, b = audit.AUDITOR, "formalgen/schema.py"
    versions = {"one": {a: "x", b: "y"}, "two": {a: "z", b: "w"}}
    assert audit.matches({a: "x", b: "w"}, versions) == []
    assert audit.matches({a: "missing"}, versions) == []
    assert audit.matches({a: "x", b: "y"}, versions) == ["one"]


def test_proof_records_and_blobs():
    modules = dict(line.split() for line in audit.proof_modules())
    assert len(modules) == 10
    assert "FORMALGEN/" + audit.AUDITOR in modules


def test_mismatched_proof_cannot_supply_mounts(monkeypatch):
    original = audit.git
    monkeypatch.setattr(audit, "git", lambda *a, **kw: b"{}" if a[0] == "show" else original(*a, **kw))
    with pytest.raises(ValueError, match="mismatch"):
        list(audit.proof_modules())
