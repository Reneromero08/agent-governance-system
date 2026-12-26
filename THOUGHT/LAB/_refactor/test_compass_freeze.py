"""Check real historical Git trees and synthetic staged blobs without staging files."""
from hashlib import sha256
import json
from unittest.mock import patch

import pytest

from CAT_CAS._lib.compass_store import ADAPTIVE, COMPASS, LIB
from CAT_CAS.tools import lab_gate
from _refactor import compass_freeze as freeze


def digest(raw):
    return sha256(raw).hexdigest()


def test_historical_missing_io_dependency_and_repaired_tree(capsys):
    tape = str(ADAPTIVE / "train_tape.json")
    assert freeze.main(["--revision", "e4e31584", tape]) == 1
    failure = capsys.readouterr().err
    assert "compass_replay.py" in failure and "6a43e253" in failure and "ed9e8757" in failure
    assert freeze.main(["--revision", "a31f45fb", tape]) == 0
    assert "73 pinned inputs" in capsys.readouterr().out


def candidate(files, changed):
    """Stub Git plumbing only. There are no corresponding working files."""
    prefix = freeze.graph.LAB
    objects = {}
    entries = []
    for path, (mode, data) in files.items():
        oid = digest(b"object" + data)
        entries.append(f"{mode} {oid} 0\t{prefix / path}\0")
        objects[oid] = data

    def git(command, *args):
        if command == "diff":
            assert "--cached" in args
            return b"".join(f"{prefix / p}\0".encode() for p in changed)
        if command == "ls-files":
            if "--modified" in args:
                return b""
            assert "--stage" in args
            return "".join(entries).encode()
        assert command == "cat-file" and args[0] == "blob"
        return objects[args[1]]

    return patch.object(freeze.graph, "git", git)


@pytest.mark.parametrize("mode,content,ok", [
    ("100644", b"new", True), ("100755", b"new", True), ("100644", b"old", False),
    ("120000", b"new", False), (None, b"new", False),
])
def test_transitive_index_only_freeze(mode, content, ok, capsys):
    home = COMPASS / "fixture"
    report = home / "results.json"
    source = LIB / "compass_replay.py"
    tape = json.dumps(dict(sources=dict(io=digest(b"new")), paid=digest(b"[]"), raw=digest(b"{}"))).encode()
    files = {report: ("100644", json.dumps({"sources": {"train_tape.json": digest(tape)}}).encode()),
             home / "train_tape.json": ("100644", tape),
             home / "train_paid.jsonl": ("100644", b"[]"),
             home / "train_raw.jsonl": ("100644", b"{}"),
             home / "unrelated.py": ("100644", b"new")}
    if mode:
        files[source] = (mode, content)
    with candidate(files, [report, source]):
        assert freeze.main(["--staged"]) == int(not ok)
    if not ok:
        assert str(source) in capsys.readouterr().err


def test_unrelated_changes_skip_blob_reads():
    with patch.object(freeze.graph, "git", return_value=b"THOUGHT/LAB/CAT_CAS/tools/helper.py\0") as git:
        assert freeze.main(["--staged"]) == 0
        git.assert_called_once()


def test_unpinned_imports_follow_candidate_code_only():
    home = COMPASS / "fixture"
    root, mid = home / "main.py", home / "helper.py"
    unstaged, new = home / "local.py", home / "new.py"
    bodies = {root: b"import helper", mid: b"import local, new", unstaged: b"pass"}
    dirty = {unstaged, new, home / "unrelated.py"}
    warnings = list(freeze.import_warnings({root: digest(bodies[root])}, bodies, dirty, bodies.__getitem__))
    assert len(warnings) == 2
    assert any(f"unstaged {unstaged}" in w for w in warnings)
    assert any(f"untracked {new}" in w for w in warnings)
    assert not list(freeze.import_warnings({root: "", unstaged: "", new: ""}, {**bodies, new: b""},
                                           {unstaged, new}, bodies.__getitem__))


def test_cached_edges_still_check_each_records_own_pins():
    home = COMPASS / "fixture"
    root, child, other = (home / f"{name}.py" for name in ("main", "helper", "other"))
    blobs = {root: b"import helper", child: b"pass"}
    dirty = {child, other}
    targets = freeze.import_targets(blobs, dirty, blobs.__getitem__)
    def warnings(pins):
        return list(freeze.import_warnings(pins, blobs, dirty, blobs.__getitem__, targets=targets))
    assert not warnings({root: "", child: ""})
    assert len(warnings({root: ""})) == 1
    assert not warnings({root: "", child: ""})


def test_bad_record_is_rejected():
    tape = COMPASS / "fixture/tape.json"
    for data in (b"{}", b"[]", b'{"x":0,"x":1}', b"invalid"):
        with candidate({tape: ("100644", data)}, [tape]):
            assert freeze.main(["--staged"]) == 1


def test_changed_lab_gate_propagates_freeze_failure(monkeypatch):
    calls = []

    def run(name, cmd, **kwargs):
        if name == "compass_freeze":
            calls.append((cmd[-2:], kwargs["cwd"]))
            return False
        return True

    monkeypatch.setattr(lab_gate.sys, "argv", ["lab_gate.py", "--changed"])
    monkeypatch.setattr(lab_gate, "staged_names", lambda: {"THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/x.json"})
    monkeypatch.setattr(lab_gate, "run", run)
    monkeypatch.setattr(lab_gate, "ascii_check", lambda: True)
    assert lab_gate.main() == 1
    assert calls == [(["_refactor.compass_freeze", "--staged"], lab_gate.LAB.parent)]


def test_named_inputs_follow_sibling_and_lab_paths():
    roots = [COMPASS / name / "results.json" for name in ("selective_resolution", "discovery_law")]
    assert freeze.check(roots, "94ee5372")


@pytest.mark.parametrize("name,rule", freeze.RESEALED.items())
def test_exact_historical_receipts_survive_reseal(name, rule, capsys):
    assert freeze.main(["--revision", rule["revision"], name]) == 0
    assert freeze.main(["--revision", "2a610d8c3", name]) == 0
    assert "2 resealed inputs" in capsys.readouterr().out
    root = freeze.Path(name)
    evidence = root.with_name(next(iter(rule["certified"])))
    blobs = freeze.inventory("2a610d8c3")
    def read(path):
        return freeze.graph.git("cat-file", "blob", blobs[path]) + (b" " if path == evidence else b"")
    inputs = freeze.Measurements(freeze.historical_reader(root, read, set()))
    inputs.record(root, rule["root_sha256"])
    with pytest.raises(ValueError, match="Evidence drift"):
        inputs.verify()


@pytest.mark.parametrize("tape", sorted(freeze.TAPES), ids=lambda p: p.parent.name)
def test_frozen_tape_and_nested_inputs(tape):
    from CAT_CAS._lib.compass_store import disk

    inputs = freeze.FrozenMeasurements()
    inputs.record(tape, digest(disk(tape)))
    inputs.verify()
    reader = LIB / "compass_measurements.py"
    assert inputs.pins[reader] == "f61a1e49bcbd1de3728df859de8bdd2f3983494d1d321b7592d09e0425783db1"
    assert all(LIB / f"compass_{key}.py" in inputs.pins for key in freeze.TAPE_LIBRARIES)
    broken = freeze.FrozenMeasurements(lambda path: b"changed" if path == reader else disk(path))
    broken.record(tape, digest(disk(tape)))
    with pytest.raises(ValueError, match="Evidence drift"):
        broken.read(reader)


def test_bridge_lookups_are_scoped_and_keep_digest_checks():
    from CAT_CAS._lib.compass_store import disk

    assert len(freeze.BRIDGE_ALIASES) == 16
    for (home, name), producer in freeze.BRIDGE_ALIASES.items():
        raw = json.dumps({"hashes": {name: digest(disk(producer))}}).encode()
        receipt = home / "fixture.json"
        inputs = freeze.FrozenMeasurements(lambda path: raw if path == receipt else disk(path))
        inputs.record(receipt, digest(raw))
        assert inputs.read(producer) == disk(producer)
        assert home / name not in inputs.pins
        sibling = COMPASS / "other" / "fixture.json"
        other = freeze.FrozenMeasurements(lambda path: raw if path == sibling else b"wrong")
        other.record(sibling, digest(raw))
        with pytest.raises(ValueError, match="Evidence drift"):
            other.read(sibling.parent / name)
