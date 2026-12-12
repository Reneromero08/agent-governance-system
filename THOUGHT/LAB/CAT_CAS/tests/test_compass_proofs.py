"""FRAME: calibration. Standalone proof receipts and kernel drift checks."""
import json
from pathlib import Path

import pytest

from CAT_CAS.tools import audit_compass_proofs as audit


@pytest.mark.parametrize("name,count", [
    ("radical_readout", 6), ("selective_resolution", 25), ("intervention_calibration", 14),
    ("shared_world", 12), ("new_measurements", 13),
])
def test_live_receipts(name, count):
    assert audit.check(name) == count


@pytest.mark.parametrize("file", ["verification.json", "verify.py", "Radical.lean", "results.json"])
def test_changed_input_stops_before_lean(monkeypatch, file):
    read = Path.read_bytes
    target = audit.ROOT / "radical_readout" / file
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b" " if p == target else b""))
    monkeypatch.setattr(audit, "proof", lambda *_: pytest.fail("Unexpected kernel invocation"))
    with pytest.raises(ValueError, match="Changed proof input"):
        audit.check("radical_readout")


@pytest.mark.parametrize("field", ["version", "dependencies", "status", "sha256", "lock_sha256"])
def test_any_difference_from_the_pinned_kernel_output_fails(monkeypatch, field):
    receipt = json.loads((audit.ROOT / "shared_world/verification.json").read_bytes())

    def changed(path, expected):
        assert set(expected) == {"SharedWorld." + s for s in receipt["dependencies"]}
        result = dict(version=receipt["lean"], status=receipt["status"], dependencies=expected.copy(),
                      sha256=receipt["code"], lock_sha256=receipt["lock"])
        if field == "dependencies":
            result[field]["SharedWorld.uniqueHit"] = ["unexpected"]
        else:
            result[field] = "changed"
        return result

    monkeypatch.setattr(audit, "proof", changed)
    with pytest.raises(ValueError, match="Kernel output differs"):
        audit.check("shared_world")
