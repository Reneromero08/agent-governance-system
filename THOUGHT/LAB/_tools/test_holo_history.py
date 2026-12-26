import sqlite3
from unittest.mock import patch

from _refactor.repo_graph import SCHEMA
from _tools import compass_inventory

import pytest

from _lib.env_paths import lab_root
from _lib.verification.holo_history import reader, snapshot
from _tools import holo_history as history, holo_native


def test_all_three_real_archives_and_non_head_generations():
    assert list(history.verify().values()) == [[0, 89, 178], [0, 109, 219], [0, 205, 411]]


def test_select_by_id_reject_ties_wrong_root_missing_and_implicit_coercion():
    name, row = next(iter(history.registry().items()))
    zero = row["roots"]["0"]
    with reader(holo_native.registry()["readers"]) as native:
        args = lab_root(), name, row["sha256"], native
        with snapshot(*args, commit_id=zero) as (drive, info):
            assert info["generation"] == 0 and info["full_audit"]
        assert drive._mm is None
        for kwargs in (dict(generation=False), dict(generation=0, commit_id=zero),
                       dict(generation=-1), dict(generation=999999),
                       dict(commit_id=zero[:12]), dict(expected_root=zero)):
            with pytest.raises(ValueError), snapshot(*args, **kwargs):
                pytest.fail("wrong generation accepted")
        with patch.object(native, "mount", side_effect=AssertionError):
            with pytest.raises(ValueError), snapshot(lab_root(), name, "0" * 64, native):
                pytest.fail("changed bytes reached mount")


def test_graph_expires_new_history_route_without_hiding_binary_warning():
    db = sqlite3.connect(":memory:")
    try:
        db.executescript(SCHEMA)
        name, row = next(iter(history.registry().items()))
        files = {history.INDEX: history.PIN, holo_native.INDEX: holo_native.PIN,
                 name: row["sha256"], **holo_native.registry()["readers"]}
        db.executemany("INSERT INTO files VALUES (?,?,1,1,0)",
                       [("THOUGHT/LAB/" + p, h) for p, h in files.items()])
        db.execute("INSERT INTO gaps VALUES (?,0,'binary holo requires native audit','HFS5')",
                   ("THOUGHT/LAB/" + name,))
        case, = compass_inventory.inventory(db)["inventory"]
        assert case["native_target"]["command"] == "holo-history"
        assert case["status"] == "inspect"
        db.execute("UPDATE files SET sha='changed' WHERE path=?", ("THOUGHT/LAB/" + history.INDEX,))
        assert "native_target" not in compass_inventory.inventory(db)["inventory"][0]
    finally:
        db.close()
