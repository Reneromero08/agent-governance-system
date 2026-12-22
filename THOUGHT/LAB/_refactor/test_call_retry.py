"""Exercise the scheduled calls path with a private publication database."""
import subprocess
from unittest.mock import Mock, call

import pytest

if __package__:
    from . import graph_search as g
else:
    import graph_search as g


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "CONTROL", tmp_path / "indexes.db")
    monkeypatch.setattr(g, "worker_peak", lambda _: 0)
    monkeypatch.setattr(g, "memory_pressure", lambda: None)
    monkeypatch.setattr(g.time, "sleep", lambda _: None)
    monkeypatch.setattr(g, "call_inputs", Mock(return_value=("new", {}, b"", {})))
    monkeypatch.setattr(g, "call_index", Mock(return_value={"nodes": 12}))
    monkeypatch.setattr(g, "schedule_recheck", Mock(return_value=True))
    g.record("calls", dict(generation="old", format=g.index_format("calls")))
    def run():
        g.run_scheduled("calls", None, g.read_state()["calls"])
        return g.read_state()["calls"]
    return run


def test_late_edit_indexes_once_then_noop_returns_to_idle(worker):
    assert worker()["generation"] == "new"
    g.call_inputs.return_value = ("late", {}, b"", {})
    assert worker()["generation"] == "late"
    assert "recheck_at" not in worker()
    assert "rounds" not in worker()
    assert g.call_index.call_count == 2
    assert g.schedule_recheck.call_args_list == [call("calls", 20), call("calls", 40)]


def test_conflicts_back_off_without_advancing_and_preserve_two_pass_limit(worker):
    g.call_index.return_value = None
    for n in range(1, 6):
        state = worker()
        assert state["generation"] == "old"
        assert state["retries"] == 2 * n
        assert ("recheck_at" in state) == (n < 5)
    assert g.schedule_recheck.call_args_list == [call("calls", n) for n in (20, 40, 80, 160)]
    assert g.call_index.call_count == 10
    g.call_index.return_value = {"nodes": 42}
    state = worker()
    assert state["generation"] == "new" and "retries" not in state
    assert state["rounds"] == 1


def test_success_then_aborted_catchup_preserves_verified_generation(worker):
    g.call_inputs.side_effect = [("a", {}, b"", {}), ("b", {}, b"", {})]
    g.call_index.side_effect = [{"nodes": 42}, None]
    state = worker()
    assert (state["generation"], state["nodes"], state["retries"]) == ("a", 42, 1)
    g.schedule_recheck.assert_called_once_with("calls", 20)


def test_failed_scheduling_cannot_override_pressure_or_claim_a_timer(worker, monkeypatch):
    monkeypatch.setattr(g, "memory_pressure", Mock(side_effect=[("user", 1, 0, 0), ("user", 2, 3, 2)]))
    g.schedule_recheck.return_value = False
    state = worker()
    assert state["generation"] == "old" and state["pressure"] == "active memory stalls"
    assert "recheck_at" not in state
    g.call_index.assert_not_called()


def test_native_error_propagates_without_retry(worker):
    g.call_index.side_effect = RuntimeError("invalid index")
    with pytest.raises(RuntimeError, match="invalid index"):
        worker()
    g.schedule_recheck.assert_not_called()
    assert g.read_state()["calls"]["generation"] == "old"


def test_fixed_timer_only_starts_the_guarded_service(monkeypatch):
    run = Mock()
    monkeypatch.setattr(g.subprocess, "run", run)
    monkeypatch.setattr(g, "worker_group", Mock())
    assert g.schedule_recheck("calls", 20)
    cmd = run.call_args.args[0]
    assert "--on-active=20s" in cmd and "--unit=ags-graph-calls-recheck" in cmd
    assert cmd[-5:] == ["/usr/bin/systemctl", "--user", "start", "--no-block",
                        "ags-graph-index@calls.service"]
    run.side_effect = subprocess.TimeoutExpired(cmd, 5)
    assert not g.schedule_recheck("calls", 40)
    g.worker_group.side_effect = ValueError("outside worker")
    assert not g.schedule_recheck("calls", 40)
    assert run.call_count == 2


def test_status_only_promises_pending_recheck(monkeypatch):
    if __package__:
        from .ags_graph import index_status
    else:
        from ags_graph import index_status
    state = dict(generation="old", recheck_at=120, deferred=90, format=g.index_format("calls"))
    assert index_status("calls", state, "old", set(), "", 100) == "synced"
    assert index_status("calls", state, "new", set(), "", 100).endswith("source recheck in 20s")
    assert "recheck" not in index_status("calls", state, "new", set(), "", 123)
    assert "recheck" not in index_status("calls", state, "new", {"ags-graph-index@calls.service"}, "", 100)
