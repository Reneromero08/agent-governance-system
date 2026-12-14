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


@pytest.mark.parametrize("suffix", [".md", ".MD", ".markdown"])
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
    body = b"line one\n" + (b"\xff" if suffix == ".md" else "\u03c0".encode())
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
