"""Drive the publication scheduler without contacting the user manager."""
from unittest.mock import Mock
import pytest

if __package__:
    from . import live_graph as live
else:
    import live_graph as live

g = live.engines
prefix = "ags-graph-index@"


@pytest.fixture
def events(monkeypatch, tmp_path):
    files = {"a.py": "a", "a.md": "b"}
    state = {"semantic": {"extensions": [".py"]}}
    status = {}
    for name in ("semantic", "calls", "docs"):
        status[prefix + name + ".service"] = "inactive"
        status[prefix + name + ".timer"] = "active"
    monkeypatch.setattr(live, "CBM", tmp_path / "absent")
    monkeypatch.setattr(g, "read_state", Mock(return_value=state))
    monkeypatch.setattr(g, "snapshot", Mock(return_value=("gen", files, {})))
    monkeypatch.setattr(live.subprocess, "check_output", lambda *a, **kw: "\n\n".join(
        f"Id={k}\nActiveState={v}" for k, v in status.items()))
    run = Mock()
    monkeypatch.setattr(live.subprocess, "run", run)
    queue = live.IndexEvents()
    queue.poll(False)
    assert len(run.call_args.args[0][4:]) == 3
    run.reset_mock()
    return queue, files, state, status, run


def test_no_feedback_and_selective_changes(events):
    queue, files, _, _, run = events
    queue.poll(False)
    assert g.snapshot.call_count == g.read_state.call_count == 1
    queue.poll(True)
    assert not run.called
    files["a.md"] = "new"
    queue.poll(True)
    assert run.call_args.args[0][4:] == [prefix + "docs.service"]
    files["b.py"] = files.pop("a.py")
    queue.poll(True)
    assert set(run.call_args.args[0][4:]) == {prefix + n + ".service" for n in ("calls", "semantic")}
    files.pop("a.md")
    queue.poll(True)
    assert run.call_args.args[0][4:] == [prefix + "docs.service"]


@pytest.mark.parametrize("caught_up", [False, True])
def test_coalesce_while_busy(events, caught_up):
    queue, files, state, status, run = events
    status[prefix + "docs.service"] = "activating"
    for n in ("1", "2", "3"):
        files["a.md"] = n
        queue.poll(True)
    assert queue.pending == {"docs": g.document_generation(files)}
    assert not run.called
    status[prefix + "docs.service"] = "inactive"
    if caught_up:
        state["docs"] = dict(format=g.index_format("docs"), generation=queue.pending["docs"])
    queue.poll(False)
    queue.poll(False)
    assert run.call_count == int(not caught_up)


def test_respect_disabled_failed_and_retrying_units(events):
    queue, files, state, status, run = events
    status[prefix + "docs.timer"] = "inactive"
    status[prefix + "calls.service"] = "failed"
    state["semantic"]["recheck_at"] = 123
    files.update({"a.py": "2", "a.md": "2"})
    queue.poll(True)
    state["semantic"] = dict(deferred=123, extensions=[".py"])
    files["a.py"] = "3"
    queue.poll(True)
    assert not run.called and not queue.pending


def test_gitlink_and_matching_publication(events):
    queue, files, state, _, run = events
    g.snapshot.return_value = ("next", files, {"vendor": "rev"})
    queue.poll(True)
    assert run.call_args.args[0][4:] == [prefix + "calls.service"]
    run.reset_mock()
    files["note.md"] = "extra"
    state["docs"] = dict(format=g.index_format("docs"), generation=g.document_generation(files))
    queue.poll(True)
    assert not run.called


def test_busy_call_manifest_does_not_block_documents(events, monkeypatch):
    queue, files, _, _, run = events
    with monkeypatch.context() as patch:
        patch.setattr(g, "call_key", Mock(side_effect=live.sqlite3.OperationalError("busy")))
        files["a.md"] = "edited"
        queue.poll(True)
        assert run.call_args.args[0][4:] == [prefix + "docs.service"]
    queue.poll(True)
    assert run.call_args.args[0][4:] == [prefix + "calls.service"]
