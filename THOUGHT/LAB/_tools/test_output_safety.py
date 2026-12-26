"""First captures protect the index and the original while replay stays read-only."""
import ast
from pathlib import Path
import sqlite3
from unittest.mock import patch

import pytest

from _lib.experiments import measurements, outputs
from _tools import lab_inventory


def test_deleted_or_staged_and_redirected_results_cannot_be_captured():
    name = "THOUGHT/LAB/absent.json"
    target = outputs.REPO / name
    for replies in ([b"index\0"], [b"", name.upper().encode() + b"\0"]):
        with patch.object(outputs.subprocess, "check_output", side_effect=replies), \
                patch.object(outputs.os, "open") as create:
            with pytest.raises(FileExistsError):
                outputs.record(target, {}, check=False)
            create.assert_not_called()
    with pytest.raises(ValueError):
        outputs.create_once(target.parent / ".." / "redirect.json", b"{}")


def test_missing_replay_never_falls_through_to_capture():
    with patch.object(measurements, "create_once") as create:
        with pytest.raises(ValueError, match="Missing"):
            measurements.record(Path(__file__).parent, "absent-replay.json", {}, style="observer")
        create.assert_not_called()


def test_sealed_resound_writer_stays_byte_identical():
    from _lib import experiments
    import json
    from hashlib import sha256

    lab = Path(__file__).resolve().parents[1]
    ledger = lab / "CAT_CAS/active/birth_of_a_compass/knowability_reports/resound_ledger.json"
    key = "_lib/experiments/__init__.py"
    assert sha256((lab / key).read_bytes()).hexdigest() == json.loads(ledger.read_bytes())["seal"][key]
    with patch.object(outputs, "create_once") as create:
        outputs.record("fresh.json", {"value": 1}, check=False)
        create.assert_called_once_with("fresh.json", b'{"value":1}\n')
        assert experiments.record is not outputs.record


def test_parent_walk_and_exclusive_creation():
    target = Path(__file__).absolute()
    with patch.object(outputs, "_reserved", return_value=False), \
            patch.object(outputs.os, "open", return_value=22) as create, \
            patch.object(outputs.os, "close"), patch.object(outputs.os, "fdopen") as wrap:
        outputs.create_once(target, b"raw")
        flags = create.call_args.args[1]
        for flag in (outputs.os.O_EXCL, outputs.os.O_CREAT, outputs.os.O_NOFOLLOW):
            assert flags & flag
        assert create.call_args.kwargs == {"dir_fd": 22}
        wrap.return_value.__enter__.return_value.write.assert_called_once_with(b"raw")


def test_scoped_view_preserves_other_writers_and_unique_citations():
    db = sqlite3.connect(":memory:")
    try:
        db.executescript("""
          CREATE TABLE edges(src,dst,basis);
          INSERT INTO edges VALUES ('a','THOUGHT/LAB/x/result.json','sha256'),
           ('a','THOUGHT/LAB/x/result.json','sha256'), ('b','THOUGHT/LAB/x/result.json','inferred');
        """)
        tree = ast.parse("(Path(__file__).parent / 'result.json').write_text(json.dumps(result))")
        rows = lab_inventory.output_risks(db, [("x/a.py", tree), ("x/b.py", tree)],
                                          {"x/result.json": "a"}, "x/a.py")
        row, = rows
        assert (row["drivers"], row["citations"]) == (2, 1)
    finally:
        db.close()
