"""Exercise cross-engine isolation without live indexes, timers or checkout writes."""
import hashlib
from unittest.mock import Mock, call

import pytest

if __package__:
    from . import graph_search as g
else:
    import graph_search as g


@pytest.fixture
def indexes(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "ROOT", tmp_path)
    monkeypatch.setattr(g, "STATE", tmp_path)
    monkeypatch.setattr(g, "BASE", tmp_path)
    monkeypatch.setattr(g, "CONTROL", tmp_path / "indexes.db")
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr(g, "worker_peak", lambda _: 0)
    monkeypatch.setattr(g, "memory_pressure", lambda: None)
    monkeypatch.setattr(g, "snapshot", Mock(return_value=("all", {"file.py": "hash"}, {})))
    monkeypatch.setattr(g, "sem_run", Mock(return_value=dict(slot=1, extensions=[".py"], files_indexed=1)))
    monkeypatch.setattr(g, "docs_run", Mock(return_value=1))
    monkeypatch.setattr(g, "schedule_recheck", Mock(return_value=True))
    monkeypatch.setattr(g, "watcher_advanced", Mock(return_value=False))
    monkeypatch.syspath_prepend(str(g.Path(g.__file__).parent))
    import live_graph
    monkeypatch.setattr(live_graph, "boundary", lambda: None)
    def run(name="semantic"):
        g.refresh(name)
        return g.read_state()[name]
    return run


def test_semantic_retries_changed_inputs_and_leaves_calls_alone(indexes):
    g.record("calls", {"generation": "calls", "rounds": 2})
    g.record("semantic", {"slot": 0, "generation": "old"})
    g.sem_run.return_value = {"moved": "file.py"}
    for _ in range(4):
        state = indexes()
        assert (state["slot"], state["generation"]) == (0, "old")
    assert "recheck_at" not in state
    assert g.schedule_recheck.call_args_list == [call("semantic", n) for n in (20, 40, 80)]
    assert g.read_state()["calls"] == {"generation": "calls", "rounds": 2}
    g.sem_run.return_value = dict(slot=1, extensions=[".py"], files_indexed=1)
    state = indexes()
    assert state["slot"] == 1 and state["rounds"] == 1
    assert "recheck_at" not in indexes()
    assert g.sem_run.call_count == 5


def test_semantic_late_change_and_unrelated_churn(indexes):
    first = indexes()
    g.snapshot.return_value = ("new", {"file.py": "next"}, {})
    g.sem_run.return_value = dict(slot=0, extensions=[".py"], files_indexed=1)
    second = indexes()
    assert second["generation"] != first["generation"]
    assert g.sem_run.call_args.args[0]["slot"] == 1
    g.snapshot.return_value = ("later", {"file.py": "next", "x.bin": "skip"}, {})
    assert "rounds" not in indexes()
    assert g.sem_run.call_count == 2
    assert g.schedule_recheck.call_args_list == [call("semantic", 20), call("semantic", 40)]


def test_semantic_failure_does_not_publish_or_schedule(indexes):
    g.sem_run.side_effect = ValueError("broken model")
    with pytest.raises(ValueError, match="broken model"):
        indexes()
    assert not g.read_state()
    g.schedule_recheck.assert_not_called()


def test_timer_is_scoped_to_guarded_semantic_service(monkeypatch):
    run = Mock()
    monkeypatch.setattr(g.subprocess, "run", run)
    monkeypatch.setattr(g, "worker_group", Mock())
    assert g.schedule_recheck("semantic", 20)
    g.worker_group.assert_called_once_with("semantic")
    cmd = run.call_args.args[0]
    assert "--unit=ags-graph-semantic-recheck" in cmd
    assert cmd[-1] == "ags-graph-index@semantic.service"
    with pytest.raises(ValueError):
        g.schedule_recheck("unknown", 20)
    assert run.call_count == 1


def test_xerj_key_tracks_only_allowed_paths_and_full_hashes():
    files = {"a.md": "one", "mod/AGENTS.md": "two"}
    key = g.document_generation(files)
    assert g.document_generation({"mod/AGENTS.md": "two", "a.md": "one",
                                  "AGENTS.md": "skip", "app.py": "ignored"}) == key
    for changed in ({"a.md": "one"}, {**files, "added.md": "one"},
                    {**files, "a.md": "three"}, {"b.md": "one", "mod/AGENTS.md": "two"}):
        assert g.document_generation(changed) != key


def test_xerj_code_only_change_skips_worker_and_manifest(indexes, tmp_path, monkeypatch):
    data = b"a" * 3001
    (tmp_path / "guide.md").write_bytes(data)
    files = {"guide.md": hashlib.sha256(data).hexdigest()}
    g.snapshot.return_value = ("all", files, {})
    state = indexes("docs")
    assert state["generation"] == g.document_generation(files)
    g.snapshot.return_value = ("change", {**files, "app.py": "next"}, {})
    with monkeypatch.context() as m:
        m.setattr(g, "document_batch", Mock(side_effect=AssertionError("unexpected scan")))
        assert indexes("docs") == state
    (tmp_path / "guide.md").write_bytes(data + b"b")
    g.snapshot.return_value = ("new", {"guide.md": hashlib.sha256(data + b"b").hexdigest()}, {})
    assert indexes("docs")["generation"] != state["generation"]
    assert g.docs_run.call_count == 2
    g.schedule_recheck.assert_not_called()


def test_semantic_pressure_defers_even_when_timer_is_unavailable(indexes, monkeypatch):
    g.record("semantic", dict(slot=1, generation="verified"))
    samples = [("user", 10, 0, 0), ("user", 15, 3, 1)]
    monkeypatch.setattr(g, "memory_pressure", Mock(side_effect=samples))
    g.schedule_recheck.return_value = False
    state = indexes()
    assert state["slot"] == 1 and state["generation"] == "verified"
    assert state["pressure"] == "active memory stalls" and "recheck_at" not in state
    g.sem_run.assert_not_called()


def test_xerj_failed_publication_cannot_look_current_on_revert(indexes, tmp_path):
    first = indexes("docs")
    (tmp_path / "temp.md").write_bytes(b"draft")
    g.snapshot.return_value = ("added", {"temp.md": hashlib.sha256(b"draft").hexdigest()}, {})
    g.docs_run.return_value = 0
    with pytest.raises(ValueError, match="Incomplete document update"):
        indexes("docs")
    assert g.read_state()["docs"]["generation"] is None
    g.snapshot.return_value = ("reverted", {"code.py": "edited"}, {})
    assert indexes("docs")["generation"] == first["generation"]
    g.docs_run.assert_called_with(dict(rows=[], removed=["temp.md"], expected=0))


def test_xerj_timeout_keeps_pending_ids_and_retries_fresh_documents(indexes, tmp_path):
    indexes("docs")
    path = tmp_path / "guide.md"
    path.write_bytes(b"draft")
    g.snapshot.return_value = ("one", {"guide.md": hashlib.sha256(b"draft").hexdigest()}, {})
    g.docs_run.side_effect = g.XerjStartupTimeout("elapsed=15")
    for n in range(4):
        state = indexes("docs")
        assert state["generation"] is None and state["pressure"] == "XERJ startup timeout"
        assert ("recheck_at" in state) == (n < 3)
    assert g.schedule_recheck.call_args_list == [call("docs", n) for n in (20, 40, 80)]
    path.write_bytes(b"published")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    files = {"guide.md": sha}
    g.snapshot.return_value = ("two", files, {})
    indexes("docs")
    g.docs_run.side_effect = None
    state = indexes("docs")
    assert state["generation"] == g.document_generation(files)
    assert "recheck_at" not in state and "pressure" not in state
    assert g.docs_run.call_args.args[0]["rows"] == [("guide.md", sha, "guide\npublished")]
    assert g.schedule_recheck.call_count == 4


def test_xerj_integrity_failure_never_retried_as_timeout(indexes, tmp_path):
    (tmp_path / "guide.md").write_bytes(b"test")
    g.snapshot.return_value = ("new", {"guide.md": hashlib.sha256(b"test").hexdigest()}, {})
    g.docs_run.side_effect = ValueError("XERJ document count differs from the graph")
    with pytest.raises(ValueError, match="document count"):
        indexes("docs")
    assert g.read_state()["docs"]["generation"] is None
    g.schedule_recheck.assert_not_called()
