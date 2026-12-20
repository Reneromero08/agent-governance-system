"""The historical overlay neither restores files nor substitutes live names."""
from unittest.mock import Mock

from _refactor import graph_audit as audit


def test_git_citations(monkeypatch):
    db = Mock()
    db.execute.return_value.fetchone.return_value = ("pin",)
    monkeypatch.setattr(audit, "current", lambda src, pin: (audit.graph.ROOT / src).read_bytes())
    rows = list(audit.git_citations(db))
    assert len(rows) == len(set(rows)) == 15
    assert len({r[1] for r in rows}) == 10
    assert sum(r[-1].endswith("/") for r in rows) == 2
    monkeypatch.setattr(audit, "current", lambda src, pin: None)
    assert not list(audit.git_citations(db))


def test_wrong_object_is_never_linked(monkeypatch):
    db = Mock()
    db.execute.return_value.fetchone.return_value = ("pin",)
    monkeypatch.setattr(audit, "current", lambda src, pin: (audit.graph.ROOT / src).read_bytes())
    monkeypatch.setattr(audit.subprocess, "check_output", lambda *a, **k: ("0" * 40 + " blob\n") * 10)
    assert not list(audit.git_citations(db))
