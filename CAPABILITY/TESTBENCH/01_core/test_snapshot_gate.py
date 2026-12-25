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


def test_auto_snapshot_dir_runs_and_cleans_up_ephemeral_copy(tmp_path, monkeypatch):
    run_dir = tmp_path / "run-test"
    verify_dir = run_dir / "verify"
    run_dir.mkdir(mode=0o700)
    monkeypatch.setattr(gate, "endpoints", lambda pin: (REF, "url"))
    monkeypatch.setattr(gate, "allocate_auto_verify_dir", lambda: (run_dir, verify_dir))
    populated = []
    monkeypatch.setattr(gate, "_populate_checkout", lambda folder, ref: populated.append((folder, ref)))
    monkeypatch.setattr(gate, "run_prepared", Mock(return_value=0))

    rc = cli.main(["--full", "--snapshot", PIN, "--auto-snapshot-dir"])
    assert rc == 0
    assert populated == [(verify_dir, REF)]
    assert not run_dir.exists()


def test_snapshot_rejects_both_explicit_and_auto_dir(tmp_path):
    assert cli.main(["--full", "--snapshot", PIN, "--snapshot-dir", str(tmp_path), "--auto-snapshot-dir"]) == 1


def test_push_main_cli_routes_lab_main_and_blocks_boundary(monkeypatch):
    def fake_git(*args):
        key = " ".join(args)
        return {
            "symbolic-ref HEAD": gate.snapshot_push.MAIN,
            "rev-parse --verify refs/remotes/origin/main^{commit}": BASE,
            "rev-parse --verify refs/heads/main^{commit}": TIP,
            "ls-remote --exit-code origin refs/heads/main": f"{BASE}\t{gate.snapshot_push.MAIN}",
            f"rev-list --count {TIP}..{BASE}": "0",
            f"rev-list --reverse {PIN}": TIP,
        }[key]

    monkeypatch.setattr(gate.snapshot_push, "git", fake_git)
    monkeypatch.setattr(gate, "endpoints", lambda pin: (REF, "url"))

    # 1. LAB_PAYLOAD -> runs lab_checks and pushes snapshot
    lab_scope_res = gate.lab_scope.ScopeResult(
        route=gate.lab_scope.PathClass.LAB_PAYLOAD,
        paths={
            gate.lab_scope.PathClass.LAB_PAYLOAD: ("THOUGHT/LAB/x.py",),
            gate.lab_scope.PathClass.LAB_BOUNDARY_CONTROL: (),
            gate.lab_scope.PathClass.MAIN: (),
        },
    )
    monkeypatch.setattr(gate.lab_scope, "classify_commits", lambda commits: lab_scope_res)
    monkeypatch.setattr(gate.lab_checks, "main", lambda argv: 0)
    pushed = []
    monkeypatch.setattr(gate, "_push_snapshot_ref", lambda pin, tip: (pushed.append((pin, tip)), 0)[1])
    assert gate.push_main_cli([]) == 0
    assert pushed == [(PIN, TIP)]

    # 2. MAIN (with separate Lab commit) -> checks Lab paths, runs auto-snapshot gate, pushes
    main_scope_res = gate.lab_scope.ScopeResult(
        route=gate.lab_scope.PathClass.MAIN,
        paths={
            gate.lab_scope.PathClass.LAB_PAYLOAD: ("THOUGHT/LAB/x.py",),
            gate.lab_scope.PathClass.LAB_BOUNDARY_CONTROL: (),
            gate.lab_scope.PathClass.MAIN: ("CAPABILITY/TOOLS/utilities/snapshot_gate.py",),
        },
    )
    monkeypatch.setattr(gate.lab_scope, "classify_commits", lambda commits: main_scope_res)
    monkeypatch.setattr(gate.lab_checks, "check", lambda paths, revision=None: ())
    monkeypatch.setattr(gate, "_has_valid_main_receipt", lambda b, t: False)
    gate_calls = []
    monkeypatch.setattr(cli, "main", lambda argv: (gate_calls.append(argv), 0)[1])
    pushed.clear()
    assert gate.push_main_cli([]) == 0
    assert gate_calls and "--auto-snapshot-dir" in gate_calls[0]
    assert pushed == [(PIN, TIP)]

    # 3. LAB_BOUNDARY_CONTROL -> refuses snapshot push
    boundary_res = gate.lab_scope.ScopeResult(
        route=gate.lab_scope.PathClass.LAB_BOUNDARY_CONTROL,
        paths={
            gate.lab_scope.PathClass.LAB_PAYLOAD: (),
            gate.lab_scope.PathClass.LAB_BOUNDARY_CONTROL: ("THOUGHT/LAB/LAB_CONTRACT.md",),
            gate.lab_scope.PathClass.MAIN: (),
        },
    )
    monkeypatch.setattr(gate.lab_scope, "classify_commits", lambda commits: boundary_res)
    assert gate.push_main_cli([]) == 1


def test_publish_prunes_superseded_snapshot_receipts(tmp_path, monkeypatch):
    receipt = {
        "type": "CI_OK",
        "head": TIP,
        "base_ref": BASE,
        "base_sha": BASE,
        "mode": "full",
        "plan_hash": "3" * 64,
        "risk_groups": [],
        "suites": ["core"],
        "timestamp": "2026-12-24T00:00:00+00:00",
    }
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate.snapshot_push, "ROOT", tmp_path)
    snap_dir = tmp_path / "LAW/CONTRACTS/_runs/snapshots"
    snap_dir.mkdir(parents=True)
    old_receipt = snap_dir / f"{'0' * 40}..{BASE}.json"
    old_receipt.write_text('{"old": true}\n', encoding="utf-8")

    writer = gate.ci_local_gate.GuardedWriter(
        project_root=tmp_path,
        tmp_roots=["LAW/CONTRACTS/_runs/_tmp"],
        durable_roots=["LAW/CONTRACTS/_runs"],
    ) if hasattr(gate, "ci_local_gate") else cli.GuardedWriter(
        project_root=tmp_path,
        tmp_roots=["LAW/CONTRACTS/_runs/_tmp"],
        durable_roots=["LAW/CONTRACTS/_runs"],
    )
    gate.publish(writer, PIN, receipt)
    assert not old_receipt.exists()
    assert (snap_dir / f"{PIN}.json").is_file()
