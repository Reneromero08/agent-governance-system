"""FRAME: calibration. Test staged map checks with in-memory Git responses."""
from unittest.mock import patch

import pytest

from tools import build_lab_map as maps, lab_gate


def snapshot(files):
    rows = b"".join(b"100644 " + str(i).encode() + b" 0\t" + name.encode() + b"\0"
                    for i, name in enumerate(files))
    data = list(files.values())

    def git(cmd, cwd):
        assert cwd == maps.LAB
        if cmd[1] == "ls-files":
            return rows
        assert cmd[1:3] == ["cat-file", "blob"]
        return data[int(cmd[-1])].encode()

    with patch.object(maps.subprocess, "check_output", side_effect=git), \
         patch.object(maps.Path, "read_text", side_effect=AssertionError("live read")), \
         patch.object(maps.os, "walk", side_effect=AssertionError("live inventory")):
        return {p.relative_to(maps.LAB).as_posix(): v
                for p, v in maps.stale_documents(maps.Inputs.staged()).items()}


def test_count_changes_are_not_navigation_changes():
    files = {"CAT_CAS/active/one/run.py": "", "SIBLING_PROJECTS_INDEX.json": "{}"}
    files.update(snapshot(files))
    files["CAT_CAS/active/one/another file.py"] = ""
    assert not snapshot(files)
    files["CAT_CAS/active/two/run.py"] = ""
    assert list(snapshot(files)) == ["CAT_CAS/LAB_MAP.md"]
    files.update(snapshot(files))
    files["CAT_CAS/LAB_MAP.md"] = "stale"
    assert list(snapshot(files)) == ["CAT_CAS/LAB_MAP.md"]


def test_staged_records_drive_all_generated_outputs():
    files = {"SIBLING_PROJECTS_INDEX.json": "{}"}
    files.update(snapshot(files))
    files["CAT_CAS/control/records_tracks_extra.json"] = '{"experiments":[{"path":"example"}]}'
    stale = snapshot(files)
    assert set(stale) == {"CAT_CAS/LAB_MAP.md", "CAT_CAS/control/EXPERIMENT_LEDGER.md", "LAB_INDEX.md"}
    assert "example" in stale["CAT_CAS/control/EXPERIMENT_LEDGER.md"]


def test_lab_index_follows_project_guide_changes():
    catalog = "SIBLING_PROJECTS_INDEX.json"
    files = {catalog: '{"projects":[{"name":"A/B","front_door":"A/B/guide.md"}]}'}
    files.update(snapshot(files))
    assert "[A/B](A/B/guide.md)" in files["LAB_INDEX.md"]
    files[catalog] = files[catalog].replace("guide.md", "current.md")
    updated = snapshot(files)["LAB_INDEX.md"]
    assert "[A/B](A/B/current.md)" in updated
    assert "A/B/guide.md" not in updated


def test_staged_inventory_skips_cache_and_unrelated_prefix():
    folder = maps.CC / "active/one"
    inputs = maps.Inputs({folder / "file": None, folder / "__pycache__/old": None,
                          folder.parent / "one_more/file": None})
    assert inputs.count(folder) == 1
    with pytest.raises(SystemExit):
        maps.main(["--staged", "--write"])


def test_changed_gate_checks_index():
    with patch.object(lab_gate, "staged_names", return_value={"THOUGHT/LAB/CAT_CAS/README.md"}), \
         patch.object(lab_gate, "run", return_value=True) as run, \
         patch.object(lab_gate, "ascii_check", return_value=True), \
         patch.object(lab_gate.sys, "argv", ["lab_gate.py", "--changed"]):
        assert lab_gate.main() == 0
    cmd, = [call.args[1] for call in run.call_args_list if call.args[0] == "lab_map"]
    assert cmd[-2:] == ["--check", "--staged"]
