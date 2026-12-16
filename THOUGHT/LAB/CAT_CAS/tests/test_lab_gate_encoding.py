"""Check the staged content without touching the user's Git index."""
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import lab_gate


@pytest.mark.parametrize("status, expected", [(0, True), (1, False), (128, False)])
def test_frontier_gate_scopes_index_and_propagates_errors(status, expected):
    with patch.object(lab_gate.subprocess, "run") as diff, \
         patch.object(lab_gate, "run", return_value=False) as check:
        diff.return_value.returncode = status
        assert lab_gate.frontier_check() is expected
        args = diff.call_args.args[0]
        assert "--no-renames" in args and "--cached" in args
        assert args[-2:] == ["HORMIGUA_MESSAGE_BOARD.md", "_refactor/handoffs/"]
        if status == 1:
            check.assert_called_once_with(
                "frontier_board", [lab_gate.sys.executable, "-B", "_refactor/board.py", "--check-staged"],
                cwd=lab_gate.LAB.parent)
        else:
            check.assert_not_called()


def test_frontier_failure_blocks_changed_gate():
    with patch.object(lab_gate.sys, "argv", ["lab_gate.py", "--changed"]), \
         patch.object(lab_gate, "frontier_check", return_value=False):
        assert lab_gate.main() == 1


@pytest.mark.parametrize("suffix", [".md", ".MD", ".markdown", ".json", ".txt"])
def test_markdown_symbols_and_unicode_filename(suffix):
    rel = f"THOUGHT/LAB/CAT_CAS/notes \u03c0{suffix}"
    staged = b"M\0" + rel.encode() + b"\0"
    text = "A \u2192 B \u2260 C \u2014 \u03c0".encode()
    with patch.object(lab_gate.subprocess, "check_output", side_effect=[staged, text]) as git:
        assert lab_gate.ascii_check()
        assert git.call_args.args[0][-1] == ":" + rel


@pytest.mark.parametrize("suffix", [".py", ".sh", ".json", ".txt", ".md"])
def test_invalid_content_is_reported_at_the_staged_line(suffix, capsys):
    rel = Path("THOUGHT/LAB/CAT_CAS") / ("example" + suffix)
    body = b"line one\n" + (b"\xff" if suffix in (".md", ".txt", ".json") else "\u03c0".encode())
    with patch.object(lab_gate, "staged_lab_files", return_value=[lab_gate.ROOT / rel]):
        with patch.object(lab_gate.subprocess, "check_output", return_value=body):
            assert not lab_gate.ascii_check()
    assert f"{rel.as_posix()}:2" in capsys.readouterr().out


def test_check_rename_destination_and_skip_unchanged_rename():
    staged = (b"R100\0old.py\0THOUGHT/LAB/CAT_CAS/moved.py\0"
              b"R090\0old.md\0THOUGHT/LAB/CAT_CAS/new.md\0"
              b"M\0THOUGHT/LAB/ORACLE/other.py\0")
    with patch.object(lab_gate.subprocess, "check_output", return_value=staged):
        assert lab_gate.staged_lab_files() == [lab_gate.LAB / "new.md"]


def test_lints_use_staged_only_experiments_and_siblings(monkeypatch):
    from tools import canon_lint, frame_lint, moonshot_lint, staged_view

    view = staged_view.View(lab_gate.ROOT)
    exp = frame_lint.AUDIT / "experiments" / "only staged.py"
    stage = moonshot_lint.FRONTIER / "n200_example"
    candidate = stage / "candidate.py"
    proof = stage / "lean_proofs" / "sample.lean"
    report = stage / "STATUS.md"
    view.blobs = {p: b"oid" for p in (exp, candidate, proof, report)}
    view.texts = {exp: '"""FRAME: bridge"""', candidate: "import numpy", report: "BRANCH_STATUS: OPEN"}
    for module in (canon_lint, frame_lint, moonshot_lint):
        monkeypatch.setattr(module, "view", view)
    assert exp in frame_lint.experiment_files() and exp in canon_lint.experiment_files()
    assert any(e.startswith("F3") for e in frame_lint.check())
    assert any(e.startswith("C1") for e in canon_lint.check_experiment(exp))
    errors = moonshot_lint.check_paths([candidate, proof], check_agents_guard=False)
    assert {e[:2] for e in errors} >= {"M1", "M2", "M4"}
    view.texts[report] = "BRANCH_STATUS: CROSSED"
    assert not moonshot_lint.check_paths([proof], check_agents_guard=False)


def test_index_reader_uses_object_ids_and_rejects_links():
    from tools.staged_view import View

    view = View(lab_gate.ROOT)
    path = lab_gate.LAB / "AGENTS.md"
    view.blobs = {path: b"abc"}
    with patch.object(view, "git", return_value=b"abc blob 6\nstaged\n") as git:
        assert view.text(path) == "staged"
        git.assert_called_once_with("cat-file", "--batch", data=b"abc\n")
    view.texts.clear()
    view.blobs[path] = None
    with pytest.raises(ValueError, match="regular files"):
        view.text(path)


def test_board_shortcut_still_validates_cards_and_rejects_mixed_payload(monkeypatch):
    board = "THOUGHT/LAB/_refactor/handoffs/ABC.md"
    monkeypatch.setattr(lab_gate.sys, "argv", ["lab_gate.py", "--changed"])
    monkeypatch.setattr(lab_gate, "staged_names", lambda: {board})
    with patch.object(lab_gate, "frontier_check", return_value=True) as check, patch.object(lab_gate, "run") as run:
        assert lab_gate.main() == 0
        check.assert_called_once()
        run.assert_not_called()
    assert "formalgen" in lab_gate.routes({board, "THOUGHT/LAB/FORMULA/evidence_x.json"})
    assert "compass_freeze" in lab_gate.routes({board, board + ".py"})
    assert "frame" in lab_gate.routes({board, "THOUGHT/LAB/CAT_CAS/tools/lab_gate.py"})
    assert "moonshot" in lab_gate.routes({"THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/new/run.py"})
    assert "frame" not in lab_gate.routes({"THOUGHT/LAB/EIGEN_HOLO/notes.md"})


def test_probe_relaxes_metadata_only(monkeypatch):
    from tools import canon_lint, moonshot_lint, staged_view

    view = staged_view.View(lab_gate.ROOT)
    path = moonshot_lint.FRONTIER / "n200_example/probe.py"
    view.blobs = {path: b"oid"}
    for module in (canon_lint, moonshot_lint):
        monkeypatch.setattr(module, "view", view)
    source = '"""FRAME: exploration"""\nimport numpy'
    view.texts[path] = source
    assert not canon_lint.check_experiment(path)
    check = lambda: moonshot_lint.check_paths([path], check_agents_guard=False)
    assert {e[:2] for e in check()} == {"M4"}
    for extra in ("BRANCH_STATUS: CROSSED", "VERIFIED", "FRAME: readout", "CLAIM: yes"):
        view.texts[path] = source.replace('exploration', 'exploration\n' + extra)
        assert {e[:2] for e in check()} == {"M1", "M4"}
        assert {e[:2] for e in canon_lint.check_experiment(path)} == {"C1", "C2"}
