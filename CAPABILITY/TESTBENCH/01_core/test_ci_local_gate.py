import os
from threading import Event

import pytest

import CAPABILITY.TOOLS.utilities.ci_local_gate as ci_local_gate


def test_git_stdout_preserves_leading_porcelain_status_column(monkeypatch):
    class Result:
        returncode = 0
        stdout = " D THOUGHT/LAB/model.json\n"
        stderr = ""

    monkeypatch.setattr(ci_local_gate.subprocess, "run", lambda *args, **kwargs: Result())
    assert ci_local_gate._git_stdout(["git", "status", "--porcelain=v1"]) == (
        " D THOUGHT/LAB/model.json"
    )


def test_status_entry_paths_handles_renames_and_windows_separators():
    assert ci_local_gate._status_entry_paths("R  old.py -> new.py") == ("old.py", "new.py")
    assert ci_local_gate._status_entry_paths(r"?? folder\file.py") == ("folder/file.py",)


def test_non_exempt_status_lines_include_untracked_and_ignore_thought():
    status = "\n".join(
        [
            " M CAPABILITY/TOOLS/utilities/push_test_plan.py",
            "?? scratch.txt",
            "?? THOUGHT/LAB/probe.txt",
        ]
    )
    assert ci_local_gate._non_exempt_status_lines(status) == [
        " M CAPABILITY/TOOLS/utilities/push_test_plan.py",
        "?? scratch.txt",
    ]


def test_rename_is_not_exempt_when_only_destination_is_in_thought():
    status = "R  CAPABILITY/old.py -> THOUGHT/LAB/old.py"
    assert ci_local_gate._non_exempt_status_lines(status) == [status]


def test_rename_is_exempt_when_both_paths_are_in_thought():
    status = "R  THOUGHT/LAB/old.py -> THOUGHT/LAB/new.py"
    assert ci_local_gate._non_exempt_status_lines(status) == []


def test_ensure_clean_tree_fails_before_expensive_checks(monkeypatch, capsys):
    monkeypatch.setattr(
        ci_local_gate,
        "_git_stdout",
        lambda args, required=False: "?? untracked.py",
    )
    assert not ci_local_gate._ensure_clean_tree("before checks")
    assert "before checks" in capsys.readouterr().err


def test_ensure_clean_tree_allows_only_thought_changes(monkeypatch):
    monkeypatch.setattr(
        ci_local_gate,
        "_git_stdout",
        lambda args, required=False: " M THOUGHT/LAB/experiment.py",
    )
    assert ci_local_gate._ensure_clean_tree("before checks")


def test_resolve_base_sha_dereferences_commit(monkeypatch):
    calls = []

    def fake_git(args, required=False):
        calls.append((args, required))
        return "b" * 40

    monkeypatch.setattr(ci_local_gate, "_git_stdout", fake_git)
    assert ci_local_gate._resolve_base_sha("origin/main") == "b" * 40
    assert calls == [
        (["git", "rev-parse", "--verify", "origin/main^{commit}"], True)
    ]
    assert ci_local_gate._resolve_base_sha(None) is None


def test_head_movement_is_rejected(monkeypatch, capsys):
    monkeypatch.setattr(
        ci_local_gate,
        "_git_stdout",
        lambda args, required=False: "c" * 40,
    )
    assert not ci_local_gate._ensure_head_unchanged("a" * 40)
    error = capsys.readouterr().err
    assert "HEAD changed during verification" in error
    assert "a" * 40 in error
    assert "c" * 40 in error


def test_unchanged_head_is_accepted(monkeypatch):
    head = "a" * 40
    monkeypatch.setattr(
        ci_local_gate,
        "_git_stdout",
        lambda args, required=False: head,
    )
    assert ci_local_gate._ensure_head_unchanged(head)


def test_freeze_base_returns_label_sha_and_immutable_diff_ref(monkeypatch):
    monkeypatch.setattr(ci_local_gate, "resolve_base_ref", lambda explicit=None: "origin/main")
    monkeypatch.setattr(ci_local_gate, "_resolve_base_sha", lambda base_ref: "b" * 40)
    assert ci_local_gate._freeze_base(None) == ("origin/main", "b" * 40, "b" * 40)


def test_freeze_base_preserves_initial_history(monkeypatch):
    monkeypatch.setattr(ci_local_gate, "resolve_base_ref", lambda explicit=None: None)
    monkeypatch.setattr(ci_local_gate, "_resolve_base_sha", lambda base_ref: None)
    assert ci_local_gate._freeze_base("0" * 40) == (None, None, "0" * 40)


def test_full_mode_runs_canon_governance_and_critic_with_frozen_range(monkeypatch):
    head = "a" * 40
    base = "b" * 40
    stages = []

    monkeypatch.setattr(ci_local_gate, "_git_stdout", lambda args, required=False: head)
    monkeypatch.setattr(ci_local_gate, "_ensure_clean_tree", lambda phase: True)
    monkeypatch.setattr(ci_local_gate, "_ensure_head_unchanged", lambda expected: True)
    monkeypatch.setattr(ci_local_gate, "_freeze_base", lambda explicit=None: ("origin/main", base, base))
    monkeypatch.setattr(ci_local_gate, "changed_paths", lambda frozen: (["AGENTS.md"], False, False))
    monkeypatch.setattr(
        ci_local_gate,
        "plan_payload",
        lambda paths, **kwargs: {
            "mode": "full",
            "plan_hash": "c" * 64,
            "risk_groups": [],
            "suites": [{"name": "core", "paths": ["CAPABILITY/TESTBENCH"]}],
        },
    )
    monkeypatch.setattr(ci_local_gate, "run_plan", lambda payload, *, env: 0)

    def fake_stage(name, args, *, env=None):
        stages.append((name, list(args), env))
        return 0

    monkeypatch.setattr(ci_local_gate, "_run_stage", fake_stage)
    rc = ci_local_gate.main(["--full", "--no-token"])
    assert rc == 0
    assert [s[0] for s in stages] == ["canon-governance", "critic", "mcp-governance", "contracts"]
    assert stages[0][2] == {"CANON_GOVERNANCE_DIFF_RANGE": f"{base}..{head}"}
    assert stages[1][2] == {"CRITIC_DIFF_RANGE": f"{base}..{head}"}


@pytest.mark.parametrize("science_rc", [0, 1])
def test_full_mode_runs_formalgen_science_stage_on_science_changes(monkeypatch, science_rc):
    head = "a" * 40
    base = "b" * 40
    stages = []

    monkeypatch.setattr(ci_local_gate, "_git_stdout", lambda args, required=False: head)
    monkeypatch.setattr(ci_local_gate, "_ensure_clean_tree", lambda phase: True)
    monkeypatch.setattr(ci_local_gate, "_ensure_head_unchanged", lambda expected: True)
    monkeypatch.setattr(ci_local_gate, "_freeze_base", lambda explicit=None: ("origin/main", base, base))
    monkeypatch.setattr(
        ci_local_gate,
        "changed_paths",
        lambda frozen: (["THOUGHT/LAB/FORMALGEN/corpus/examples/cat_cas_xor_tape.mechanism.json"], False, False),
    )
    monkeypatch.setattr(
        ci_local_gate,
        "plan_payload",
        lambda paths, **kwargs: {
            "mode": "full",
            "plan_hash": "c" * 64,
            "risk_groups": [],
            "suites": [{"name": "core", "paths": ["CAPABILITY/TESTBENCH"]}],
        },
    )
    monkeypatch.setattr(ci_local_gate, "run_plan", lambda payload, *, env: 0)
    receipts = []
    monkeypatch.setattr(ci_local_gate, "_write_receipt", lambda **kw: receipts.append(kw["head"]))

    def stage(name, args, **kwargs):
        stages.append(name)
        return science_rc if name == "formalgen-science" else 0

    monkeypatch.setattr(ci_local_gate, "_run_stage", stage)
    rc = ci_local_gate.main(["--full"])
    assert rc == science_rc
    assert receipts == ([] if science_rc else [head])
    assert "formalgen-science" in stages


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory modes")
def test_checkout_with_private_modes_needs_no_scratch(monkeypatch):
    monkeypatch.setattr(ci_local_gate, "_private_directory", lambda path: True)
    monkeypatch.setattr(ci_local_gate.ags_lab, "resolve_scratch", lambda path: pytest.fail("unexpected"))
    env = ci_local_gate._test_environment()
    assert env["TMPDIR"] == env["PYTEST_DEBUG_TEMPROOT"]
    assert env["TMPDIR"].endswith("/_runs/_tmp/pytest/private")


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory modes")
def test_gate_redirects_all_test_temp_to_validated_scratch(tmp_path, monkeypatch):
    monkeypatch.setenv("AGS_LAB_SCRATCH", str(tmp_path))

    def resolve(path):
        assert path == tmp_path
        return path

    monkeypatch.setattr(ci_local_gate.ags_lab, "resolve_scratch", resolve)
    monkeypatch.setattr(ci_local_gate, "_private_directory", lambda p: p.parent == tmp_path)
    env = ci_local_gate._test_environment()
    assert {env[k] for k in ("TMPDIR", "TMP", "TEMP", "PYTEST_DEBUG_TEMPROOT")} == {
        str(tmp_path / "ags-gate-pytest")
    }
    monkeypatch.setattr(ci_local_gate, "_private_directory", lambda p: False)
    with pytest.raises(RuntimeError, match="cannot enforce"):
        ci_local_gate._test_environment()

    def unavailable(path):
        raise RuntimeError("no allocation")

    monkeypatch.setattr(ci_local_gate.ags_lab, "resolve_scratch", unavailable)
    with pytest.raises(RuntimeError, match="AGS_LAB_SCRATCH"):
        ci_local_gate._test_environment()


@pytest.mark.parametrize("failure", [None, "formalgen-science", "mcp-governance", "contracts", "tests"])
@pytest.mark.parametrize("serial", [True, False])
def test_science_and_suites_must_both_pass(monkeypatch, failure, serial):
    calls = []
    started = Event()
    tests_started = Event()
    env = {"TMPDIR": "pytest-only"}

    def run(name, args, **kwargs):
        calls.append(name)
        if name == "formalgen-science":
            assert args[1:] == ["THOUGHT/LAB/FORMALGEN/cli.py", "check"]
            started.set()
            if not serial and failure not in ("mcp-governance", "contracts"):
                assert tests_started.wait(5)
        return 2 if name == failure else 0

    def plan(payload, **kwargs):
        assert kwargs["env"] == env
        assert started.wait(5)
        calls.append("tests")
        tests_started.set()
        return 2 if failure == "tests" else 0

    monkeypatch.setattr(ci_local_gate, "_run_stage", run)
    monkeypatch.setattr(ci_local_gate, "run_plan", plan)
    rc = ci_local_gate._run_verification({}, env, science=True, serial=serial)
    assert rc == (2 if failure else 0)
    if failure is None:
        assert sorted(calls) == ["contracts", "formalgen-science", "mcp-governance", "tests"]
        if serial:
            assert calls == ["mcp-governance", "contracts", "formalgen-science", "tests"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory modes")
def test_private_disk_fallback_works_outside_codex_and_rejects_ramfs(tmp_path, monkeypatch):
    # On private-mode filesystems pytest itself runs under the checkout; model sibling paths.
    project = tmp_path / "project"
    state = tmp_path / "state"
    project.mkdir()
    monkeypatch.setattr(ci_local_gate, "PROJECT_ROOT", project)
    monkeypatch.delenv("AGS_LAB_SCRATCH", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    monkeypatch.setattr(
        ci_local_gate.ags_lab,
        "resolve_scratch",
        lambda path=None: (_ for _ in ()).throw(RuntimeError("no codex turn")),
    )
    monkeypatch.setattr(ci_local_gate, "_filesystem_type", lambda p: "ext4")
    monkeypatch.setattr(ci_local_gate, "_private_directory", lambda p: p.name == "ags-gate")

    resolved = ci_local_gate.resolve_private_disk_dir()
    assert resolved == state / "ags-gate"

    monkeypatch.setenv("XDG_STATE_HOME", str(project / "inside"))
    with pytest.raises(RuntimeError, match="outside checkout"):
        ci_local_gate.resolve_private_disk_dir()

    monkeypatch.setenv("XDG_STATE_HOME", str(state))
    monkeypatch.setattr(ci_local_gate, "_filesystem_type", lambda p: "tmpfs")
    with pytest.raises(RuntimeError, match="RAM-backed"):
        ci_local_gate.resolve_private_disk_dir()

    monkeypatch.setattr(ci_local_gate, "_filesystem_type", lambda p: "ext4")
    monkeypatch.setattr(ci_local_gate, "_private_directory", lambda p: False)
    with pytest.raises(RuntimeError, match="mode 0700"):
        ci_local_gate.resolve_private_disk_dir()
