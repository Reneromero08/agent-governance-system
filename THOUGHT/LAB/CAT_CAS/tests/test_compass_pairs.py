"""FRAME: calibration. Exercise the Compass adapter against a real FormalGen pair."""
import json
from unittest.mock import Mock

import pytest

from CAT_CAS._lib import compass_pairs as pairs
from _refactor import paired_replay


@pytest.fixture
def example(monkeypatch):
    # Only the live Lean and experiment calculations are stand-ins. Use the
    # actual loader, pair validation, byte comparison and strict chain audit.
    folder = paired_replay.COMPASS / "studies/memory/online_map"
    names = ("blend", "weight")
    records = [json.loads((folder / f"evidence_{name}.json").read_bytes()) for name in names]
    direct, bridge = records[0]["direct"], records[1]["bridge"]
    monkeypatch.setattr(pairs.policy, "proof", Mock(return_value=direct))
    monkeypatch.setattr(pairs.policy, "bridge", Mock(return_value=bridge))
    return dict(source=folder / "Online.lean", theorems=list(direct["dependencies"]),
                files=[folder / f"map_{name}.mechanism.json" for name in names],
                names=names, proof_ids=bridge["proof_ids"], replay=Mock(return_value=42),
                seal=Mock(return_value=records),
                encode=lambda obj: (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode())


def test_compass_policy_and_formalgen_custody(example):
    audit = pairs.verify_pair(**example)
    assert audit["strict_passed"] and audit["evidence_custody"]["files_scanned"] == 2
    pairs.policy.proof.assert_called_once_with(example["source"], example["theorems"])
    value, mechanisms, direct, bridge = example["seal"].call_args.args
    pairs.policy.bridge.assert_called_once_with(mechanisms, example["proof_ids"])
    assert (value, direct, bridge) == (42, pairs.policy.proof.return_value, pairs.policy.bridge.return_value)


@pytest.mark.parametrize("key,value,error", [
    ("accepted", 1, "certificate"),
    ("mechanism_file", "other.json", "certificate"),
    ("upstream_receipt_hash", "wrong", "receipt link"),
])
def test_strict_binding_before_encoding(example, key, value, error):
    example["seal"].return_value[1]["formalgen_certification"][key] = value
    example["encode"] = Mock(side_effect=AssertionError("Encoded an invalid pair"))
    with pytest.raises(ValueError, match=error):
        pairs.verify_pair(**example)


def test_read_only_comparison_rejects_even_a_newline(example):
    encode = example["encode"]
    example["encode"] = lambda record: encode(record) + b"\n"
    with pytest.raises(ValueError, match="Receipt differs"):
        pairs.verify_pair(**example)


def test_first_publication_is_explicit_and_cannot_repeat(example, tmp_path, monkeypatch):
    source = tmp_path / "Test.lean"
    source.write_text("example : True := by trivial")
    mechanisms = {p.name: pairs.paired.mechanism_from_json(p) for p in example["files"]}
    example.update(source=source, files=[tmp_path / name for name in mechanisms])
    monkeypatch.setattr(pairs.paired, "mechanism_from_json", lambda path: mechanisms[path.name])
    monkeypatch.setattr(pairs.paired, "audit_pair", Mock(return_value={"strict_passed": True}))
    with pytest.raises(FileNotFoundError):
        pairs.verify_pair(**example)
    assert not list(tmp_path.glob("evidence_*.json"))
    assert pairs.verify_pair(**example, write=True) == pairs.verify_pair(**example)
    with pytest.raises(FileExistsError):
        pairs.verify_pair(**example, write=True)


@pytest.mark.parametrize("existing", ["evidence_weight.json", "prior/evidence_other.json"])
def test_publication_requires_a_fresh_directory(example, tmp_path, existing):
    source = tmp_path / "Test.lean"
    source.write_text("example : True := by trivial")
    example.update(source=source, files=[tmp_path / p.name for p in example["files"]])
    path = tmp_path / existing
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        pairs.verify_pair(**example, write=True)
    pairs.policy.proof.assert_not_called()
    assert path.read_bytes() == b"existing" and not (tmp_path / "evidence_blend.json").exists()


def test_source_redirect_rejected_before_proof(example, tmp_path):
    source = tmp_path / "Test.lean"
    source.write_text("example : True := by trivial")
    redirect = tmp_path / "Redirect.lean"
    redirect.symlink_to(source)
    example["source"] = redirect
    with pytest.raises(ValueError, match="local Lean source"):
        pairs.verify_pair(**example)
    pairs.policy.proof.assert_not_called()


def test_saved_pair_audit_rejects_redirect_before_parsing(tmp_path, monkeypatch):
    monkeypatch.setattr(paired_replay, "COMPASS", tmp_path)
    folder = tmp_path / paired_replay.study("online_map")
    folder.mkdir(parents=True)
    (folder / "verify.py").write_text("")
    (folder / "evidence_first.json").write_text("{}")
    (folder / "evidence_second.json").symlink_to(folder / "evidence_first.json")
    with pytest.raises(ValueError, match="redirected path"):
        paired_replay.audit("online_map")
    with pytest.raises(ValueError, match="Unknown Compass lane"):
        paired_replay.audit("lane")
