"""FRAME: calibration. Standalone and composed proof receipts and kernel drift checks."""
import json
from pathlib import Path

import pytest

from CAT_CAS.tools import audit_compass_proofs as audit


def test_standalone_source_delegates_to_shared_policy(monkeypatch, capsys):
    src = "radical_readout/Radical.lean"
    def check(path, names):
        assert path == audit.ROOT / audit.study(src)
        assert names == ["A.x", "A.y"]
        return {"status": "checked"}
    monkeypatch.setattr(audit, "proof", check)
    audit.main(["--source", src, "--theorem", "A.x", "--theorem", "A.y"])
    assert json.loads(capsys.readouterr().out) == {"status": "checked"}
    for args in (["--theorem", "A.x"], ["--source", src],
                 ["--source", src, "--theorem", "A.x", "--theorem", "A.x"],
                 ["--source", src, "--theorem", "A.x", "radical_readout"],
                 ["--source", "../other.lean", "--theorem", "A.x"]):
        with pytest.raises(SystemExit):
            audit.main(args)


@pytest.mark.parametrize("name,count", [
    ("radical_readout", 6), ("selective_resolution", 25), ("intervention_calibration", 14),
    ("shared_world", 12), ("new_measurements", 13),
    ("blind_refinement", 21), ("calibration_drift", 17), ("moving_reference", 18),
])
def test_live_receipts(name, count):
    assert audit.check(name) == count


@pytest.mark.parametrize("file", ["verification.json", "verify.py", "Radical.lean", "results.json"])
def test_changed_input_stops_before_lean(monkeypatch, file):
    read = Path.read_bytes
    target = audit.ROOT / audit.study("radical_readout") / file
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b" " if p == target else b""))
    monkeypatch.setattr(audit, "proof", lambda *_: pytest.fail("Unexpected kernel invocation"))
    with pytest.raises(ValueError, match="Changed proof input"):
        audit.check("radical_readout")


@pytest.mark.parametrize("case,relative", [
    ("blind_refinement", "blind_refinement/verify_sweep.py"),
    ("blind_refinement", "blind_refinement/pulse_verification.json"),
    ("blind_refinement", "blind_refinement/verification.json"),
    ("blind_refinement", "blind_refinement/Blind.lean"),
    ("calibration_drift", "new_measurements/Measurement.lean"),
    ("calibration_drift", "calibration_drift/Renewal.lean"),
    ("moving_reference", "moving_reference/boundary.json"),
])
def test_prior_inputs_checked_before_compilation(monkeypatch, case, relative):
    read = Path.read_bytes
    target = audit.ROOT / audit.study(relative)
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b" " if p == target else b""))
    monkeypatch.setattr(audit, "proof", lambda *_: pytest.fail("Unexpected standalone check"))
    monkeypatch.setattr(audit, "kernel", lambda *_: pytest.fail("Unexpected composed check"))
    with pytest.raises(ValueError, match="Changed proof input"):
        audit.check(case)


@pytest.mark.parametrize("change,reason", [
    ("inherit", "Inherited axiom"), ("namespace", "declaration namespace"),
    ("import", "Expected one import"), ("content", "Expanded proof differs"),
])
def test_composition_rejects_drift_before_kernel(monkeypatch, change, reason):
    parent = {"Measurement.prior": ["propext"]}
    claims = {**parent, "Renewal.next": []}
    text = "import Measurement\n"
    if change == "inherit":
        claims["Measurement.prior"] = []
    if change == "namespace":
        claims["Other.extra"] = []
    if change == "import":
        text *= 2
    receipt = dict(dependencies=claims, code="0" * 64)
    monkeypatch.setattr(audit, "stages", lambda _: [("Renewal", text, receipt)])
    monkeypatch.setattr(audit, "standalone", lambda _: ("base", dict(dependencies=parent)))
    monkeypatch.setattr(audit, "kernel", lambda *_: pytest.fail("Unexpected composed check"))
    with pytest.raises(ValueError, match=reason):
        audit.check("calibration_drift")


@pytest.mark.parametrize("field", ["version", "dependencies", "status", "sha256", "lock_sha256"])
def test_any_difference_from_the_pinned_kernel_output_fails(monkeypatch, field):
    receipt = json.loads((audit.ROOT / audit.study("shared_world/verification.json")).read_bytes())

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
