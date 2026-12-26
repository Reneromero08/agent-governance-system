"""The change audit is advisory. A named local seal must block an edit preflight."""
import ast
from contextlib import closing
from pathlib import Path
import sqlite3
from unittest.mock import patch

import pytest

from _tools import lab, lab_drift as drift


def test_new_helpers_outputs_and_path_edits_are_compared_by_content():
    runner = "lane/run.py"
    library = "_lib/shared.py"
    files = {name: "fixed" for name in (runner, library, "lane/fact.json")}
    before = [(runner, ast.parse("def old(v): return sum(v)"))]
    after = [(runner, ast.parse("""
import sys
sys.path.append("local")
def old(v): return sum(v)
def copy(v): return max(v)
(Path(__file__).parent / 'fact.json').write_text(json.dumps(answer))
""")), (library, ast.parse("def reference(v): return max(v)\ndef total(v): return sum(v)"))]
    rows = list(drift.compare({runner}, before, after, files))
    assert {(r["kind"], r["target"]) for r in rows} == {
        ("tracked JSON writer", "lane/fact.json"), ("sys.path edit", "_lib/runtime/packages.py"),
        ("same syntax as reference", library)}
    assert not list(drift.compare({runner}, after, after, files))


def test_missing_pin_is_visible_even_after_the_hash_edge_disappears():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
        CREATE TABLE pins(path,sha,ptr);
        INSERT INTO pins VALUES ('THOUGHT/LAB/x.json','old','/seal/_lib~1f.py'),
                                ('THOUGHT/LAB/x.json','other','/other/hash'),
                                ('THOUGHT/LAB/y.json','new','/seal/lane~1file');
        """)
        row, = drift.seals(db, {"_lib/f.py": "new"}, "_lib")
        assert row["target"] == "_lib/f.py" and "mismatch" in row["kind"]
        assert len(list(drift.seals(db, {}))) == 2
        with pytest.raises(ValueError):
            list(drift.seals(db, {}, "../private"))


def test_local_draft_block_and_scalar_seal_are_distinct(capsys):
    files = {"a_ledger.json": b'{"seal":{"_lib/a.py":"old"}}',
             "b_ledger.json": b'{"seal":"' + b"0" * 64 + b'"}'}
    with patch.object(drift, "git", return_value=b"a_ledger.json\0b_ledger.json\0") as git, \
            patch.object(drift, "local_path", side_effect=lambda root, p: Path(p)), \
            patch.object(Path, "read_bytes", lambda p: files[str(p)]):
        assert lab.main(["seals", "_lib/a.py"]) == 1
        assert "a_ledger.json" in capsys.readouterr().out
        assert "-co" in git.call_args.args
        assert lab.main(["seals", "_lib/b.py"]) == 0
        files["a_ledger.json"] = b'{"seal": [], "seal":{}}'
        with pytest.raises(ValueError):
            drift.ledger_check(["_lib/b.py"])


def test_revision_and_name_injection_fail_before_git():
    with patch.object(drift, "git", side_effect=AssertionError):
        with pytest.raises(ValueError):
            list(drift.drift(None, "a" * 40, {}, [], "--help"))
        with pytest.raises(ValueError):
            drift.ledger_check(["a.py\nb.py"])
