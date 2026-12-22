"""Run the hook with synthetic stdin and local fixtures, without a Git push."""
import os
import subprocess

import pytest

from CAPABILITY.TOOLS.utilities import snapshot_push as snap

BASE, TIP = "1" * 40, "2" * 40
PIN = BASE + ".." + TIP
URL = "https://example.invalid/ags.git"
REF = snap.PushRef(TIP, TIP, snap.MAIN, BASE)


def repository(monkeypatch, **overrides):
    commands = {
        "remote get-url --push --all origin": URL,
        "remote get-url origin": URL,
        "rev-parse --is-shallow-repository": "false",
        "replace -l": "",
        "rev-parse --git-path info/grafts": ".git/info/grafts",
        "rev-parse --verify refs/remotes/origin/main": BASE,
        "symbolic-ref HEAD": snap.MAIN,
        "cat-file -t " + TIP: "commit",
        f"merge-base {BASE} {TIP}": BASE,
        f"merge-base {TIP} refs/heads/main": TIP,
    }
    monkeypatch.delenv("GIT_GRAFT_FILE", raising=False)
    commands.update(overrides)
    monkeypatch.setattr(snap, "git", lambda *args: commands[" ".join(args)])


def test_exact_snapshot_can_be_behind_local_main(monkeypatch):
    repository(monkeypatch)
    snap.validate(PIN, (REF,), "origin", URL)


@pytest.mark.parametrize("refs", [
    (), (REF, REF), (snap.PushRef("HEAD", TIP, snap.MAIN, BASE),),
    (snap.PushRef(TIP, TIP, snap.MAIN, "3" * 40),),
    (snap.PushRef(BASE, BASE, snap.MAIN, BASE),),
    (snap.PushRef(TIP, TIP, "refs/heads/other", BASE),),
    (snap.PushRef("(delete)", snap.ZERO_SHA, snap.MAIN, BASE),),
])
def test_only_one_pinned_update(refs):
    with pytest.raises(ValueError):
        snap.validate(PIN, refs, "origin", URL)


@pytest.mark.parametrize("change", [
    {"rev-parse --verify refs/remotes/origin/main": TIP},
    {"rev-parse --is-shallow-repository": "true"},
    {"replace -l": TIP},
    {"remote get-url --push --all origin": URL + "\nother"},
    {"remote get-url origin": "other"},
    {f"merge-base {BASE} {TIP}": "3" * 40},
    {f"merge-base {TIP} refs/heads/main": BASE},
    {"cat-file -t " + TIP: "tag"},
])
def test_inconsistent_repository_blocks_snapshot(monkeypatch, change):
    repository(monkeypatch, **change)
    with pytest.raises(ValueError):
        snap.validate(PIN, (REF,), "origin", URL)


@pytest.mark.parametrize("pin", ["", "HEAD", BASE + ".." + TIP[:8], BASE + ".." + BASE,
                                  snap.ZERO_SHA + ".." + TIP])
def test_reject_unpinned_and_initial_ranges(pin):
    with pytest.raises(ValueError):
        snap.validate(pin, (REF,), "origin", URL)


@pytest.mark.skipif(os.name == "nt", reason="POSIX hook")
@pytest.mark.parametrize("route,pinned,guard,allowed", [
    ("LAB_PAYLOAD", False, 0, False), ("LAB_PAYLOAD", True, 0, True),
    ("LAB_PAYLOAD", True, 1, False), ("LAB_BOUNDARY_CONTROL", True, 0, False),
    ("MAIN", False, 0, False), ("MAIN", True, 0, True),
    ("MAIN", True, 1, False), ("MAIN", True, 2, False),
])
def test_hook_with_busy_index(tmp_path, route, pinned, guard, allowed):
    # The fake Git client refuses every command, including the staged diff.
    for name, body in {
        "git": "echo INDEX; exit 1",
        "python3": """case "$*" in
  --version) exit 0 ;;
  *snapshot_push*) echo PIN ;;
  *check-push*) echo "$ROUTE" ;;
  *audit*) exit 0 ;;
  *lab_checks.py*) echo "CHECK $*"; exit "$FIXTURE_CODE" ;;
  *pre_push_guard.py*) echo RECEIPT; exit "$FIXTURE_CODE" ;;
  *) echo UNEXPECTED; exit 99 ;;
esac""",
    }.items():
        path = tmp_path / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o700)
    token = tmp_path / "LAW/CONTRACTS/_runs/ALLOW_PUSH.token"
    token.parent.mkdir(parents=True)
    token.write_text("fixture")
    env = dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin", ROUTE=route, FIXTURE_CODE=str(guard))
    env.pop("AGS_VERIFIED_SNAPSHOT", None)
    if pinned:
        env["AGS_VERIFIED_SNAPSHOT"] = PIN
    result = subprocess.run(["sh", str(snap.ROOT / ".githooks/pre-push"), "origin", URL],
                            input=f"{TIP} {TIP} {snap.MAIN} {BASE}\n", text=True,
                            cwd=tmp_path, env=env, capture_output=True)
    assert (result.returncode == 0) == allowed, result
    assert "UNEXPECTED" not in result.stdout
    assert ("INDEX" in result.stdout) == (not pinned)
    if pinned:
        assert "PIN" in result.stdout
        if route == "LAB_PAYLOAD":
            assert f"--base {BASE} --head {TIP}" in result.stdout
        if route == "MAIN":
            assert "RECEIPT" in result.stdout
