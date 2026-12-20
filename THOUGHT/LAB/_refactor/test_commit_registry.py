import hashlib
from unittest.mock import Mock

import pytest

from _refactor import commit_registry as reg


def test_registry_locations_and_classification():
    statuses = {}
    lines = {}
    for src, sha, key, line, basis in reg.entries():
        if src not in lines:
            data = (reg.LAB.parents[1] / src).read_bytes()
            assert hashlib.sha256(data).hexdigest() == sha
            lines[src] = data.decode().splitlines()
        assert key in lines[src][line - 1].lower()
        assert statuses.setdefault(key, basis) == basis
    assert set(statuses.values()) == {"local", "d02", "unresolved", "history", "fixture", "lean4", "dtc"}
    labels, _ = reg.history()
    assert {key for key, basis in statuses.items() if basis == "history"} == {
        key for (key, source), basis in labels.items() if basis == "history"}
    assert list(statuses.values()).count("history") == 96
    for _, sha, key, _, basis in reg.entries():
        if basis not in ("local", "d02"):
            assert reg.classify(labels, key, sha) == basis


def test_only_reviewed_sources_and_objects(monkeypatch):
    db = Mock()
    pin = hashlib.sha256(reg.RECEIPT.read_bytes()).hexdigest()
    receipt = str(reg.RECEIPT.relative_to(reg.LAB.parents[1]))
    db.execute.return_value = [("file", "pin"), (receipt, pin)]
    monkeypatch.setattr(reg, "entries", lambda: [
        ("file", "pin", "a", 2, "unresolved"), ("file", "pin", "b", 3, "d02"),
        ("file", "old", "c", 4, "d02"), ("file", "pin", "d", 5, "local")])
    monkeypatch.setattr(reg, "available", lambda ids: set())
    assert list(reg.edges(db)) == [("file", "git/b", "commit", "d02", 3, "")]
    db.execute.return_value = [("file", "pin")]
    assert not list(reg.edges(db))


def test_archive_and_upstream_edges_require_pins(monkeypatch):
    labels, pins = reg.history()
    rows = list(reg.entries())
    selected = [next(row for row in rows if row[-1] == kind)
                for kind in ("history", "dtc", "lean4", "fixture", "unresolved")]
    fixture = selected[3]
    assert reg.classify(labels, fixture[2], "unreviewed") == "unresolved"
    source, sha, key, line, _ = selected[0]
    selected.extend([(source, sha, key, line, "dtc"), (source, sha, "0" * 40, line, "history")])
    monkeypatch.setattr(reg, "entries", lambda: selected)
    db = Mock()
    indexed = {row[0]: row[1] for row in selected}
    for path, pin in pins.items():
        indexed[str(path.relative_to(reg.LAB.parents[1]))] = pin
    db.execute.return_value = indexed.items()
    assert [edge[1] for edge in reg.edges(db)] == [
        "git/" + key, "github/dgibson/dtc/commit/" + selected[1][2],
        "github/leanprover/lean4/commit/" + selected[2][2]]
    for path in pins:
        name = str(path.relative_to(reg.LAB.parents[1]))
        indexed[name] = "stale"
        assert not list(reg.edges(db))
        indexed[name] = pins[path]
    indexed[source] = "changed"
    assert "git/" + key not in {edge[1] for edge in reg.edges(db)}


@pytest.mark.parametrize("field", ["INVENTORY", "HISTORY"])
def test_history_rejects_changed_bytes(monkeypatch, field):
    altered = Mock()
    altered.read_bytes.return_value = b"unexpected"
    monkeypatch.setattr(reg, field, altered)
    with pytest.raises(ValueError):
        reg.history()
