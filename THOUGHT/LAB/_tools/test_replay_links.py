import json
import sqlite3
from types import SimpleNamespace

import pytest

from _tools import replay_links as links


def review(monkeypatch, *, present="other", tracked=1, pin="saved", failure=False):
    name = links.FOLDER + "case.json"
    source = links.PREFIX + name
    target = links.PREFIX + "test.py"
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE replays(src,dst,sha,kind)")
    db.execute("CREATE TABLE files(path,sha,tracked)")
    db.execute("INSERT INTO replays VALUES(?,?,?,'support')", (source, target, pin))
    if present:
        db.execute("INSERT INTO files VALUES(?,?,?)", (target, present, tracked))
    saved = dict(support={"test.py": "saved"}, supplemental={}, recorded={})
    monkeypatch.setattr(links, "blobs", lambda *_: [(name, json.dumps(saved).encode())])
    monkeypatch.setattr(links.replay, "CASES", {"case": SimpleNamespace(revision="old")})

    def verify(case, manifest, cache):
        assert manifest == saved and case.revision == "old"
        if failure:
            raise ValueError("lost revision")
        return 1

    monkeypatch.setattr(links.replay, "verify_history", verify)
    issues = []
    rows = list(links.review(db, "head", {name: "checked"}, issues))
    db.close()
    return rows, issues


@pytest.mark.parametrize("present,tracked,kind", [
    ("other", 1, "changed support"), (None, 0, "absent support"), ("saved", 0, "draft support")])
def test_history_does_not_clear_current_drift(monkeypatch, present, tracked, kind):
    rows, issues = review(monkeypatch, present=present, tracked=tracked)
    row, = rows
    assert not issues and row["history_verified"]
    assert row["current"] == present and row["kind"] == kind


def test_matching_pin(monkeypatch):
    assert review(monkeypatch, present="saved") == ([], [])


@pytest.mark.parametrize("problem", [dict(pin="altered"), dict(failure=True)])
def test_unverified_history_is_visible_even_for_unchanged_pin(monkeypatch, problem):
    rows, issues = review(monkeypatch, present=problem.get("pin", "saved"), **problem)
    assert issues and rows[0]["kind"] == "unverified history"
    assert rows[0]["verified_pins"] == 0
