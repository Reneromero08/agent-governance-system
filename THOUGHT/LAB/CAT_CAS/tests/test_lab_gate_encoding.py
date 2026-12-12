"""Check the staged content without touching the user's Git index."""
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import lab_gate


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
