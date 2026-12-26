"""Receipt compatibility and rejection paths. No installed Lean required."""
from hashlib import sha256
import json
import subprocess
from unittest.mock import patch

import pytest

from _lib import lean_replay
from _lib.experiments import inputs
from _lib.verification import proof
from _tools import qcat_proofs

HEAD = "'Result' depends on axioms: [propext,"
DATA = b"#print axioms Result\n"
SHA = sha256(DATA).hexdigest()


@pytest.fixture
def run(tmp_path, monkeypatch):
    (tmp_path / "a.lean").write_bytes(DATA)
    monkeypatch.setattr(lean_replay, "compiler", lambda v: "lean")
    result = subprocess.CompletedProcess([], 0, HEAD + "\n   Quot.sound]\n", "")
    monkeypatch.setattr(lean_replay, "compile_source", lambda *a: result)
    return result


def test_new_receipt_is_complete_exclusive_and_read_only_by_default(tmp_path, run):
    args = tmp_path, "a.lean", SHA, "a.json"
    with pytest.raises(ValueError, match="Missing"):
        proof.verify(*args, expected=1)
    value = proof.verify(*args, expected=1, check=False)
    assert value["axioms"] == [HEAD + " Quot.sound]"]
    assert proof.verify(*args, expected=1) == value
    with pytest.raises(FileExistsError):
        proof.verify(*args, expected=1, check=False)
    with pytest.raises(ValueError):
        proof.verify(*args, expected=True)
    with pytest.raises(ValueError):
        proof.verify(tmp_path, "a.lean", SHA, "../a.json", expected=1, check=False)
    value["axioms"] = [HEAD]
    (tmp_path / "a.json").write_text(json.dumps(value))
    with pytest.raises(ValueError, match="mismatch"):
        proof.verify(*args, expected=1)


@pytest.mark.parametrize("tail", ["", " sorryAx]", " bad]", " Quot.sound]\nwarning: extra"])
def test_truncated_or_forbidden_tail_never_writes(tmp_path, run, tail):
    run.stdout = HEAD + "\n" + tail
    with pytest.raises(ValueError):
        proof.verify(tmp_path, "a.lean", SHA, "a.json", expected=1, check=False)
    assert not (tmp_path / "a.json").exists()


def test_recheck_source_after_compile(tmp_path, run):
    def drift(*args):
        (tmp_path / "a.lean").write_bytes(DATA + b" ")
        return run
    with patch.object(lean_replay, "compile_source", side_effect=drift), pytest.raises(ValueError):
        proof.verify(tmp_path, "a.lean", SHA, "a.json", expected=1, check=False)
    assert not (tmp_path / "a.json").exists()


def test_every_original_pair_is_pinned():
    assert len(qcat_proofs.WAVES) == 6
    for source, sha, result, digest in qcat_proofs.WAVES:
        inputs(qcat_proofs.lab_root(), {source: sha, result: digest})
