"""Snapshot release invariants, without creating a Git checkout or pushing."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from CAPABILITY.TOOLS.utilities import ci_local_gate as cli, snapshot_gate as gate

BASE, TIP = "1" * 40, "2" * 40
PIN = BASE + ".." + TIP
REF = gate.guard.PushRef(TIP, TIP, "refs/heads/main", BASE)


@pytest.mark.parametrize("args", [
    ["--snapshot", PIN], ["--full", "--snapshot", PIN],
    ["--full", "--snapshot-dir", "/unapproved"],
    ["--full", "--snapshot", PIN, "--snapshot-dir", "/unapproved", "--base-ref", "HEAD"],
])
def test_no_fallback_to_live_gate(args, monkeypatch):
    monkeypatch.setattr(cli, "_git_stdout", Mock(side_effect=AssertionError))
    assert cli.main(args) == 1


def test_snapshot_needs_new_explicit_payload(tmp_path, monkeypatch):
    # On private-mode filesystems pytest itself runs under the checkout.
    # Model sibling paths without relying on where pytest placed tmp_path.
    monkeypatch.setattr(gate, "ROOT", tmp_path / "project")
    payload = tmp_path / "payload"
    monkeypatch.setattr(gate.ags_lab, "resolve_scratch", lambda folder: payload)
    assert gate.location(payload / "verify") == payload / "verify"
    for folder in (payload, payload / "other", payload / "nested/verify"):
        with pytest.raises(ValueError):
            gate.location(folder)
    monkeypatch.setattr(gate.os.path, "lexists", lambda p: True)
    with pytest.raises(ValueError, match="new"):
        gate.location(payload / "verify")


@pytest.mark.parametrize("relative", [".", "LAW/CONTRACTS/_runs/_tmp/pytest/private"])
def test_managed_payload_inside_checkout_is_rejected(relative, monkeypatch):
    payload = gate.ROOT / relative
    monkeypatch.setattr(gate.ags_lab, "resolve_scratch", lambda folder: payload)
    with pytest.raises(ValueError, match="outside the checkout"):
        gate.location(payload / "verify")


def test_unrelated_scratch_payload_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "ROOT", tmp_path / "project")
    monkeypatch.setattr(gate.ags_lab, "resolve_scratch", lambda folder: tmp_path)
    with pytest.raises(ValueError, match="managed Scratch"):
        gate.location(tmp_path / "different/verify")


def test_isolation_does_not_forward_live_git_or_test_overrides(monkeypatch, tmp_path):
    for name in ("GIT_INDEX_FILE", "GIT_DIR", "PYTEST_ADDOPTS", "PYTHONPATH", "AGS_PUSH_BASE"):
        monkeypatch.setenv(name, "foreign")
    env = gate.environment(tmp_path)
    assert "foreign" not in env.values()
    assert env["GIT_NO_REPLACE_OBJECTS"] == "1"
    cmd = gate.gate_command(tmp_path, REF, 4, True, True)
    assert cmd[cmd.index("--base-ref") + 1] == BASE
    assert "--full" in cmd and "--exhaustive" in cmd and "--serial" in cmd
    assert cmd[cmd.index("--bind") + 1] == str(tmp_path.parent)
    assert cmd[cmd.index("--ro-bind") + 1] == "/"


@pytest.mark.parametrize("problem", ["failed", "dirty", "receipt", "remote", "no-token", "none"])
def test_only_successful_stable_run_publishes(tmp_path, monkeypatch, problem):
    verify = Mock(side_effect=[None, ValueError("dirty") if problem == "dirty" else None])
    monkeypatch.setattr(gate, "verify_files", verify)
    runner = Mock(return_value=SimpleNamespace(returncode=1 if problem == "failed" else 0))
    monkeypatch.setattr(gate.subprocess, "run", runner)
    monkeypatch.setattr(gate, "check_receipt", Mock(return_value="checked",
                        side_effect=ValueError("receipt") if problem == "receipt" else None))
    monkeypatch.setattr(gate, "endpoints", lambda pin: (REF, "other" if problem == "remote" else "url"))
    publish = Mock()
    monkeypatch.setattr(gate, "publish", publish)

    def invoke():
        return gate.run_prepared(tmp_path, PIN, REF, "url", "writer", workers=4,
                                 exhaustive=False, serial=False, no_token=problem == "no-token")

    if problem in ("dirty", "receipt", "remote"):
        with pytest.raises(ValueError):
            invoke()
    else:
        assert invoke() == int(problem == "failed")
    assert ("--no-token" in runner.call_args.args[0]) == (problem == "no-token")
    if problem == "none":
        publish.assert_called_once_with("writer", PIN, "checked")
    else:
        publish.assert_not_called()


@pytest.mark.parametrize("field", ["head", "base_sha", "plan_hash", "mode", "suites", "risk_groups"])
def test_receipt_cannot_substitute_range_or_suite(tmp_path, monkeypatch, field):
    receipt = dict(head=TIP, base_sha=BASE, plan_hash="3" * 64, mode="full",
                   suites=["core"], risk_groups=[])
    monkeypatch.setattr(gate, "TOKEN", gate.Path("fixture"))
    (tmp_path / "fixture").write_text("receipt")
    monkeypatch.setattr(gate.guard, "load_receipt", lambda _: receipt)
    monkeypatch.setattr(gate, "git", lambda *args: b"example.py\n")
    monkeypatch.setattr(gate, "plan_payload", lambda *args, **kwargs:
                        dict(mode="full", plan_hash="3" * 64, suites=[{"name": "core"}], risk_groups=[]))
    assert gate.check_receipt(tmp_path, REF, 4, False) == receipt
    receipt[field] = "different"
    with pytest.raises(ValueError):
        gate.check_receipt(tmp_path, REF, 4, False)


def test_git_status_must_include_changed_lab_files(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "git", Mock(side_effect=[(TIP + "\n" + BASE).encode(),
                                                       b" M THOUGHT/LAB/test.py\0"]))
    with pytest.raises(ValueError, match="Dirty"):
        gate.verify_files(tmp_path, REF)


def test_receipt_location_is_range_specific():
    assert gate.snapshot_push.receipt_path(PIN).name == PIN + ".json"
    with pytest.raises(ValueError):
        gate.snapshot_push.receipt_path("../ALLOW_PUSH")


def test_cli_freezes_range_and_forwards_full_options(monkeypatch, tmp_path):
    prepare = Mock()
    run = Mock(return_value=0)
    monkeypatch.setattr(gate, "endpoints", lambda pin: (REF, "url"))
    monkeypatch.setattr(gate, "prepare", prepare)
    monkeypatch.setattr(gate, "run_prepared", run)
    assert cli.main(["--snapshot", PIN, "--snapshot-dir", str(tmp_path), "--exhaustive",
                     "--workers", "3", "--serial"]) == 0
    prepare.assert_called_once_with(tmp_path, REF)
    run.assert_called_once_with(tmp_path, PIN, REF, "url", cli.writer, workers=3, exhaustive=True,
                                serial=True, no_token=False)


def test_raw_file_hash_survives_false_clean_status(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "git", Mock(side_effect=[(TIP + "\n" + BASE).encode(), b""]))
    tree = f"100644 blob {BASE}\tfixture.py\0".encode()
    monkeypatch.setattr(gate.subprocess, "check_output", Mock(return_value=tree))
    (tmp_path / "fixture.py").write_text("changed")
    with pytest.raises(ValueError, match="mismatch"):
        gate.verify_files(tmp_path, REF)
