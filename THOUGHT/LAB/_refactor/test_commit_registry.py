import hashlib
from unittest.mock import Mock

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
    assert set(statuses.values()) == {"local", "d02", "unresolved"}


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
