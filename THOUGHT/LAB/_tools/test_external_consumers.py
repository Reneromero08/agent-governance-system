"""Cross-project holds work without a neighboring repository or a live worker."""
import sqlite3
from unittest.mock import patch
import pytest

from _refactor.graph_audit import review_edges
from _tools import external_consumers as consumers, lab_drift, lab_inventory


def test_offline_hold_is_path_based_even_after_drift():
    c = consumers.OP253
    with patch.object(lab_drift, "git", return_value=b""), patch.object(consumers, "_read", side_effect=AssertionError):
        assert lab_drift.ledger_check(["THOUGHT/LAB/" + c.target]) == [(c.target, c.label)]
        assert not lab_drift.ledger_check(["another/blind.py"])


def test_only_exact_indexed_card_and_target_yield_a_review_edge():
    c = consumers.OP253
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE meta(key,value);
        INSERT INTO meta VALUES('head','example');
        CREATE TABLE files(path,sha,tracked);
    """)
    for path, pin in ((c.target, c.digest), (c.source, c.source_sha)):
        db.execute("INSERT INTO files VALUES(?,?,1)", ("THOUGHT/LAB/" + path, pin))
    edge, = review_edges(db, "consumer")
    assert edge[2:4] == ("consumer", "external") and edge[-1] == c.label
    for path in ("_tools/op253_replay.py", "_lib/experiments/decisions.py"):
        db.execute("INSERT INTO files VALUES(?,?,1)", ("THOUGHT/LAB/" + path, "example"))
    assert [edge[3] for edge in review_edges(db, "consumer")] == ["replay", "comparison", "external"]
    db.commit()
    for col, value in (("sha", "different"), ("tracked", 0)):
        with db:
            db.execute(f"UPDATE files SET {col} = ?", (value,))
            assert lab_inventory.audit(db, "consumers")["skipped"]
            with pytest.raises(ValueError, match="Incomplete"):
                list(review_edges(db, "consumer"))
            db.rollback()
    db.close()


def test_explicit_check_refuses_changed_external_object():
    with patch.object(consumers, "_read", side_effect=[
            (consumers.LAB / consumers.OP253.target).read_bytes(), b"other"]):
        with pytest.raises(ValueError, match="OP253 evidence changed"):
            consumers.verify_op253()
