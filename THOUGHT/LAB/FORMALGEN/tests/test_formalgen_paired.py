"""The shared driver must fail closed before changing any frozen evidence."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from formalgen import paired


@pytest.fixture
def pair(tmp_path, monkeypatch):
    paths = [tmp_path / f"{name}.json" for name in ("one", "two")]
    records = [dict(receipt=dict(receipt_hash=p.stem), formalgen_certification=dict(
        mechanism_id=p.stem, mechanism_file=p.name, accepted=True,
        lean_status="lean_kernel_verified", upstream_receipt_hash="one" if i else None))
        for i, p in enumerate(paths)]
    audit = dict(strict_passed=True, strict_failures=[], certified_chain_count=1,
                 evidence_custody=dict(valid_receipts=2, files_scanned=2))
    monkeypatch.setattr(paired, "mechanism_from_json", lambda p: SimpleNamespace(mechanism_id=p.stem))
    monkeypatch.setattr(paired, "audit_theory_directory", lambda *args: audit)
    return dict(directory=tmp_path, names=("first", "second"), files=paths,
                proof=Mock(return_value="proof"), bridge=Mock(return_value="chain"),
                replay=Mock(return_value=42), seal=Mock(return_value=records),
                encode=lambda obj: obj["receipt"]["receipt_hash"].encode())


def test_creation_and_replay(pair, tmp_path):
    with pytest.raises(FileNotFoundError):
        paired.verify_pair(**pair)
    assert not list(tmp_path.iterdir())
    paired.verify_pair(**pair, create=True)
    assert paired.verify_pair(**pair)["strict_passed"]
    assert (tmp_path / "evidence_second.json").read_bytes() == b"two"
    args = pair["seal"].call_args.args
    assert args[0] == 42 and args[2:] == ("proof", "chain")


def test_conflicting_second_prevents_first_write(pair, tmp_path):
    p = tmp_path / "evidence_second.json"
    p.write_bytes(b"preserve")
    with pytest.raises(ValueError, match="differs"):
        paired.verify_pair(**pair, create=True)
    assert not (tmp_path / "evidence_first.json").exists()
    assert p.read_bytes() == b"preserve"


@pytest.mark.parametrize("field", ["mechanism_id", "upstream_receipt_hash", "lean_status", "accepted"])
def test_broken_binding_stops_before_writes(pair, tmp_path, field):
    pair["seal"].return_value[1]["formalgen_certification"][field] = False
    with pytest.raises(ValueError):
        paired.verify_pair(**pair, create=True)
    assert not list(tmp_path.iterdir())


def test_distinct_local_names_required(pair):
    for names in [("same", "same"), ("../outside", "inside"), ("one",)]:
        with pytest.raises(ValueError):
            paired.verify_pair(**(pair | dict(names=names)))
    pair["proof"].assert_not_called()
