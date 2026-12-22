"""Simulated monotonic time and isolated loopback probes, never the live index."""
import io
import json
from types import SimpleNamespace
import urllib.error
import urllib.request
from unittest.mock import MagicMock, Mock

import pytest

if __package__:
    from . import graph_search as g
else:
    import graph_search as g


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=0, ready=0, server=Mock(pid=123), probes=0)
    clock.server.poll.return_value = None

    def sleep(seconds):
        clock.now += seconds

    def probe(url, timeout):
        clock.probes += 1
        assert 0 < timeout <= 1
        if clock.now < clock.ready:
            raise urllib.error.URLError(ConnectionRefusedError(111, "refused"))
        return MagicMock()

    monkeypatch.setattr(g, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    monkeypatch.setattr(urllib.request, "urlopen", probe)
    monkeypatch.setattr(g, "startup_activity", Mock(return_value=(0, 0, False)))
    return clock


def test_fast_start_has_no_sleep(clock):
    g.await_xerj(clock.server, "local", True)
    assert clock.probes == 1 and clock.now == 0


@pytest.mark.parametrize("activity", [(1024, 0, False), (0, 10**9, False), (0, 0, True)])
def test_slow_progress_allows_immediate_readiness(clock, activity, capsys):
    clock.ready = 19
    g.startup_activity.side_effect = [(0, 0, False), activity]
    g.await_xerj(clock.server, "local", True)
    assert 19 <= clock.now < 19.11
    assert "extending startup" in capsys.readouterr().err


@pytest.mark.parametrize("background,activity,limit", [
    (True, None, 15), (False, (100, 0, True), 15),
    (True, (0, 0, False), 15), (True, (0, 0, True), 60)])
def test_deadline_is_bounded_even_if_stalled(clock, background, activity, limit):
    clock.ready = 90
    g.startup_activity.return_value = activity
    with pytest.raises(g.XerjStartupTimeout, match="ConnectionRefusedError"):
        g.await_xerj(clock.server, "local", background)
    assert clock.now == pytest.approx(limit)
    if not background:
        g.startup_activity.assert_not_called()


def test_early_exit_and_fatal_http_do_not_use_retry_budget(clock, monkeypatch):
    clock.server.poll.return_value = 9
    with pytest.raises(RuntimeError, match="code=9"):
        g.await_xerj(clock.server, "local", True)
    clock.server.poll.return_value = None
    error = urllib.error.HTTPError("local", 403, "forbidden", {}, None)
    monkeypatch.setattr(urllib.request, "urlopen", Mock(side_effect=error))
    with pytest.raises(urllib.error.HTTPError):
        g.await_xerj(clock.server, "local", True)
    assert clock.now == 0


def test_startup_failure_keeps_bounded_tail_and_sends_no_data(clock, monkeypatch, capsys):
    server = clock.server
    server.stdout = io.BytesIO(b"discard-prefix" + b"x" * 10000 + b"startup detail")
    monkeypatch.setattr(g.subprocess, "Popen", Mock(return_value=server))
    monkeypatch.setattr(g.Path, "write_text", Mock())
    clock.ready = 100
    with pytest.raises(g.XerjStartupTimeout):
        g.documents({"rows": [["private", "sha", "sensitive input"]]})
    log = capsys.readouterr().err
    assert "startup detail" in log and "discard-prefix" not in log
    assert "sensitive input" not in log
    server.terminate.assert_called_once()
    server.wait.assert_called_once_with(timeout=45)


def test_only_explicit_startup_timeout_crosses_worker_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "BASE", tmp_path)
    (tmp_path / "docs").mkdir()
    launch = Mock(return_value=json.dumps({"startup_timeout": "slow"}).encode())
    monkeypatch.setattr(g.subprocess, "check_output", launch)
    with pytest.raises(g.XerjStartupTimeout, match="slow"):
        g.docs_run({})
    launch.side_effect = g.subprocess.CalledProcessError(1, "worker")
    with pytest.raises(g.subprocess.CalledProcessError):
        g.docs_run({})
