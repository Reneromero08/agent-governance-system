"""Run the full gate on one approved, disk-backed snapshot with private Git state."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

from CAPABILITY.TOOLS.utilities import ags_lab, lab_checks, lab_scope, pre_push_guard as guard, snapshot_push
from CAPABILITY.TOOLS.utilities.push_test_plan import plan_payload

ROOT = snapshot_push.ROOT
TOKEN = Path("LAW/CONTRACTS/_runs/ALLOW_PUSH.token")
GATE = "CAPABILITY/TOOLS/utilities/ci_local_gate.py"


def endpoints(pin):
    if not re.fullmatch(r"[0-9a-f]{40}\.\.[0-9a-f]{40}", pin):
        raise ValueError("Use full BASE..TIP commit IDs")
    base, tip = pin.split("..")
    ref = guard.PushRef(tip, tip, snapshot_push.MAIN, base)
    url = snapshot_push.git("remote", "get-url", "origin")
    snapshot_push.validate(pin, (ref,), "origin", url)
    advertised = snapshot_push.git("ls-remote", "--exit-code", "origin", snapshot_push.MAIN)
    if advertised.split() != [base, snapshot_push.MAIN]:
        raise ValueError("Remote main no longer matches the pinned base")
    if snapshot_push.git("rev-list", "--merges", pin):
        raise ValueError("Snapshot requires linear history")
    return ref, url


def location(path):
    if not path.is_absolute() or path.name != "verify" or path.resolve() != path:
        raise ValueError("Expected an explicit, unlinked Scratch payload/verify path")
    if ags_lab.resolve_scratch(path.parent) != path.parent or path.is_relative_to(ROOT):
        raise ValueError("Expected managed Scratch outside the checkout")
    if os.path.lexists(path):
        raise ValueError("Snapshot directory must be new")
    return path


def environment(folder):
    # No inherited Git overrides, import paths, test selectors or agent credentials.
    return dict(PATH=os.path.dirname(sys.executable) + ":/usr/bin:/bin",
                HOME=str(folder.parent), TMPDIR=str(folder.parent), LANG="C.UTF-8",
                ELAN_HOME=os.environ.get("ELAN_HOME") or str(Path.home() / ".elan"),
                GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                GIT_NO_REPLACE_OBJECTS="1", GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1",
                GIT_TERMINAL_PROMPT="0", PYTHONDONTWRITEBYTECODE="1")


def git(folder, *args):
    return subprocess.check_output(["git", *args], cwd=folder, env=environment(folder))


def _populate_checkout(folder, ref):
    git(folder, "init", "--quiet", "--template=", "--object-format=sha1")
    objects = Path(snapshot_push.git("rev-parse", "--path-format=absolute", "--git-path", "objects"))
    (folder / ".git/objects/info/alternates").write_text(str(objects) + "\n")
    git(folder, "update-ref", "--no-deref", "HEAD", ref.local_sha)
    git(folder, "update-ref", snapshot_push.TRACKING, ref.remote_sha)
    git(folder, "read-tree", "--reset", "-u", ref.local_sha)


def prepare(folder, ref):
    location(folder).mkdir(mode=0o700)
    _populate_checkout(folder, ref)


def allocate_auto_verify_dir() -> tuple[Path, Path]:
    """Create an isolated, private, disk-backed run directory for snapshot verification."""
    from CAPABILITY.TOOLS.utilities import ci_local_gate

    base = ci_local_gate.resolve_private_disk_dir()
    if base.is_relative_to(ROOT.resolve()):
        raise ValueError("Auto snapshot directory must stay outside the checkout")
    runs_root = base / "snapshots"
    runs_root.mkdir(mode=0o700, exist_ok=True)
    if runs_root.is_symlink() or runs_root.resolve() != runs_root:
        raise ValueError("Refusing linked auto snapshot parent directory")
    run_dir = runs_root / f"run-{uuid.uuid4().hex}"
    run_dir.mkdir(mode=0o700, exist_ok=False)
    verify_dir = run_dir / "verify"
    return run_dir, verify_dir


def verify_files(folder, ref):
    if (git(folder, "rev-parse", "HEAD", snapshot_push.TRACKING).decode().split()
            != [ref.local_sha, ref.remote_sha]):
        raise ValueError("Snapshot refs changed")
    if git(folder, "status", "--porcelain=v1", "-z", "--untracked-files=all"):
        raise ValueError("Dirty snapshot, including Lab files")
    # Check raw contents against the original object store independently of Git's stat cache.
    tree = subprocess.check_output(["git", "--no-replace-objects", "ls-tree", "-rz", ref.local_sha], cwd=ROOT)
    for row in tree.split(b"\0")[:-1]:
        metadata, name = row.split(b"\t", 1)
        mode, kind, oid = metadata.split()
        path = folder / os.fsdecode(name)
        if kind == b"commit":
            if path.is_symlink() or not path.is_dir() or any(path.iterdir()):
                raise ValueError(f"Unexpected submodule contents at {path}")
            continue
        if mode == b"120000":
            data = os.fsencode(os.readlink(path))
            if not path.resolve().is_relative_to(folder):
                raise ValueError(f"External snapshot link at {path}")
        else:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular file at {path}")
            data = path.read_bytes()
        digest = hashlib.sha1(b"blob %d\0" % len(data), usedforsecurity=False)
        digest.update(data)
        if digest.hexdigest().encode() != oid:
            raise ValueError(f"Snapshot content mismatch at {path}")


def gate_command(folder, ref, workers, exhaustive, serial):
    command = ["/usr/bin/bwrap", "--die-with-parent", "--unshare-pid", "--unshare-net",
               "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
               "--bind", str(folder.parent), str(folder.parent),
               "--ro-bind", str(folder / ".git"), str(folder / ".git"),
               "--chdir", str(folder), sys.executable, "-B", GATE, "--full",
               "--base-ref", ref.remote_sha, "--workers", str(workers)]
    if exhaustive:
        command.append("--exhaustive")
    if serial:
        command.append("--serial")
    return command


def check_receipt(folder, ref, workers, exhaustive):
    source = folder / TOKEN
    if source.resolve(strict=True) != source or not source.is_file():
        raise ValueError("Expected private snapshot receipt")
    receipt = guard.load_receipt(source)
    decision = guard.validate_push((ref,), receipt)
    if not decision.allowed:
        raise ValueError(decision.reason)
    # Compute the expected plan independently, never from the live worktree or index.
    changes = git(folder, "diff", "--name-only", ref.remote_sha + ".." + ref.local_sha)
    paths = [p.strip() for p in changes.decode().splitlines() if p.strip()]
    expected = plan_payload(paths, base_ref=ref.remote_sha, exhaustive=exhaustive, workers=workers)
    for key in ("mode", "plan_hash", "risk_groups", "suites"):
        value = expected[key] if key in ("mode", "plan_hash") else [s["name"] for s in expected[key]]
        if receipt[key] != value:
            raise ValueError(f"Snapshot receipt disagrees with expected {key}")
    return receipt


def publish(writer, pin, receipt):
    import json
    import uuid

    path = snapshot_push.receipt_path(pin)
    if path.resolve() != path:
        raise ValueError("Refusing linked snapshot receipt")
    writer.open_commit_gate()
    writer.mkdir_durable(path.parent, parents=True, exist_ok=True)
    pending = path.with_suffix("." + uuid.uuid4().hex + ".pending")
    writer.write_durable(pending, json.dumps(receipt, sort_keys=True) + "\n")
    writer.safe_rename(pending, path, replace=True)
    if guard.load_receipt(path) != receipt:
        raise ValueError("Published receipt mismatch")
    for stale in path.parent.glob("*.json"):
        if stale != path and stale.is_file() and not stale.is_symlink():
            stale.unlink(missing_ok=True)
    print(f"[snapshot] Verified receipt {path.relative_to(ROOT)}")


def run_prepared(folder, pin, ref, url, writer, *, workers, exhaustive, serial, no_token):
    verify_files(folder, ref)
    if os.path.lexists(folder / TOKEN):
        raise ValueError("Snapshot already contains a receipt")
    cmd = gate_command(folder, ref, workers, exhaustive, serial)
    if no_token:
        cmd.append("--no-token")
    rc = subprocess.run(cmd, cwd=folder, env=environment(folder), check=False).returncode
    if rc:
        return rc
    verify_files(folder, ref)
    receipt = None if no_token else check_receipt(folder, ref, workers, exhaustive)
    if endpoints(pin) != (ref, url):
        raise ValueError("Origin or snapshot range changed during verification")
    if not no_token:
        publish(writer, pin, receipt)
    return 0


def run(args, writer):
    auto_dir = bool(getattr(args, "auto_snapshot_dir", False))
    if not (args.full or args.exhaustive) or args.base_ref or not args.snapshot:
        raise ValueError(
            "Use --full --snapshot BASE..TIP with either --snapshot-dir /approved/payload/verify "
            "or --auto-snapshot-dir, without --base-ref"
        )
    if bool(args.snapshot_dir) == auto_dir:
        raise ValueError("Specify exactly one of --snapshot-dir or --auto-snapshot-dir")
    ref, url = endpoints(args.snapshot)
    if auto_dir:
        run_dir, verify_dir = allocate_auto_verify_dir()
        try:
            print(f"[snapshot] Checking {args.snapshot} in {verify_dir}", flush=True)
            verify_dir.mkdir(mode=0o700, exist_ok=False)
            _populate_checkout(verify_dir, ref)
            return run_prepared(
                verify_dir,
                args.snapshot,
                ref,
                url,
                writer,
                workers=max(args.workers, 0),
                exhaustive=args.exhaustive,
                serial=args.serial,
                no_token=args.no_token,
            )
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)

    print(f"[snapshot] Checking {args.snapshot} in {args.snapshot_dir}", flush=True)
    prepare(args.snapshot_dir, ref)
    return run_prepared(
        args.snapshot_dir,
        args.snapshot,
        ref,
        url,
        writer,
        workers=max(args.workers, 0),
        exhaustive=args.exhaustive,
        serial=args.serial,
        no_token=args.no_token,
    )


def _has_valid_main_receipt(base: str, tip: str) -> bool:
    ref = guard.PushRef(tip, tip, snapshot_push.MAIN, base)
    for token in (snapshot_push.receipt_path(f"{base}..{tip}"), ROOT / TOKEN):
        if token.is_file():
            receipt = guard.load_receipt(token)
            if guard.validate_push((ref,), receipt).allowed:
                return True
    return False


def _push_snapshot_ref(pin: str, tip: str) -> int:
    env = os.environ.copy()
    env["AGS_VERIFIED_SNAPSHOT"] = pin
    cmd = [
        "git",
        "-c",
        "push.followTags=false",
        "push",
        "--no-recurse-submodules",
        "origin",
        f"{tip}:{snapshot_push.MAIN}",
    ]
    return int(subprocess.run(cmd, cwd=ROOT, env=env, check=False).returncode)


def push_main_cli(argv: list[str] | None = None) -> int:
    """One-command safe snapshot push for local main (handles Lab and Main scopes)."""
    parser = argparse.ArgumentParser(
        prog="push_main",
        description="Verify and push origin/main..HEAD via verified snapshot without touching staged files or live WIP.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Inspect range, scope, and receipt state without verifying or pushing")
    parser.add_argument("--check-only", action="store_true", help="Run verification (and mint snapshot receipt for MAIN) without pushing")
    parser.add_argument("--workers", type=int, default=4, help="pytest-xdist workers for MAIN snapshot gate")
    parser.add_argument("--exhaustive", action="store_true", help="Run exhaustive MAIN gate")
    parser.add_argument("--serial", action="store_true", help="Run FormalGen science serially in MAIN gate")
    args = parser.parse_args(argv)

    try:
        if snapshot_push.git("symbolic-ref", "HEAD") != snapshot_push.MAIN:
            raise ValueError("Expected local main branch; checkout main first")
        base = snapshot_push.git("rev-parse", "--verify", f"{snapshot_push.TRACKING}^{{commit}}")
        tip = snapshot_push.git("rev-parse", "--verify", f"{snapshot_push.MAIN}^{{commit}}")
        advertised = snapshot_push.git("ls-remote", "--exit-code", "origin", snapshot_push.MAIN).split()
        if advertised != [base, snapshot_push.MAIN]:
            raise ValueError(
                f"Remote origin/main ({advertised[0][:12] if advertised else 'unknown'}) differs from local "
                f"tracking ref ({base[:12]}). Run 'git fetch origin' and re-run."
            )
        if base == tip:
            print("[push-main] Already up to date with origin/main.")
            return 0
        if snapshot_push.git("rev-list", "--count", f"{tip}..{base}") != "0":
            raise ValueError("Local main is behind or diverged from origin/main; rebase first")
        pin = f"{base}..{tip}"
        endpoints(pin)
        commits = snapshot_push.git("rev-list", "--reverse", pin).splitlines()
        scope_result = lab_scope.classify_commits(commits)
    except (ValueError, OSError, lab_scope.ScopeViolation, subprocess.CalledProcessError) as exc:
        sys.stderr.write(f"[push-main] BLOCKED: {exc}\n")
        return 1

    route = scope_result.route
    if route is None:
        print("[push-main] No new commits to push.")
        return 0

    print(f"[push-main] Range: {base[:9]}..{tip[:9]} ({len(commits)} commits) | Scope: {route.value}", flush=True)

    if route is lab_scope.PathClass.LAB_BOUNDARY_CONTROL:
        sys.stderr.write(
            "[push-main] BLOCKED: LAB_BOUNDARY_CONTROL changes cannot use snapshot push; "
            "run lab_isolation_acceptance.py and the ordinary clean-index push route.\n"
        )
        return 1

    if route is lab_scope.PathClass.LAB_PAYLOAD:
        rc = lab_checks.main(["--base", base, "--head", tip])
        if rc != 0:
            return rc
        if args.dry_run or args.check_only:
            print("[push-main] Lab snapshot ready (not pushed).")
            return 0
        return _push_snapshot_ref(pin, tip)

    # MAIN route (may also contain separate pure LAB_PAYLOAD commits).
    lab_paths = scope_result.paths[lab_scope.PathClass.LAB_PAYLOAD]
    if lab_paths:
        errors = lab_checks.check(lab_paths, revision=tip)
        if errors:
            sys.stderr.write("[LAB] Focused Lab checks failed:\n")
            for error in errors:
                sys.stderr.write(f"  - {error}\n")
            return 1

    has_receipt = _has_valid_main_receipt(base, tip)
    if args.dry_run:
        state = "matching receipt present" if has_receipt else "needs snapshot verification gate"
        print(f"[push-main] Dry run: MAIN snapshot ({state}).")
        return 0

    if not has_receipt:
        from CAPABILITY.TOOLS.utilities import ci_local_gate

        gate_argv = ["--full", "--snapshot", pin, "--auto-snapshot-dir", "--workers", str(max(args.workers, 0))]
        if args.exhaustive:
            gate_argv.append("--exhaustive")
        if args.serial:
            gate_argv.append("--serial")
        rc = ci_local_gate.main(gate_argv)
        if rc != 0:
            return rc

    if args.check_only:
        print(f"[push-main] Verified MAIN snapshot receipt ready for {pin} (not pushed).")
        return 0
    return _push_snapshot_ref(pin, tip)


if __name__ == "__main__":
    raise SystemExit(push_main_cli())
