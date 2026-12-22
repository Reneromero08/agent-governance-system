"""Run the full gate on one approved, disk-backed snapshot with private Git state."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

from CAPABILITY.TOOLS.utilities import ags_lab, pre_push_guard as guard, snapshot_push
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


def prepare(folder, ref):
    location(folder).mkdir(mode=0o700)
    git(folder, "init", "--quiet", "--template=", "--object-format=sha1")
    objects = Path(snapshot_push.git("rev-parse", "--path-format=absolute", "--git-path", "objects"))
    (folder / ".git/objects/info/alternates").write_text(str(objects) + "\n")
    git(folder, "update-ref", "--no-deref", "HEAD", ref.local_sha)
    git(folder, "update-ref", snapshot_push.TRACKING, ref.remote_sha)
    git(folder, "read-tree", "--reset", "-u", ref.local_sha)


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
    if not (args.full or args.exhaustive) or args.base_ref or not args.snapshot or not args.snapshot_dir:
        raise ValueError("Use --full --snapshot BASE..TIP --snapshot-dir /approved/payload/verify without --base-ref")
    ref, url = endpoints(args.snapshot)
    print(f"[snapshot] Checking {args.snapshot} in {args.snapshot_dir}", flush=True)
    prepare(args.snapshot_dir, ref)
    return run_prepared(args.snapshot_dir, args.snapshot, ref, url, writer, workers=max(args.workers, 0),
                        exhaustive=args.exhaustive, serial=args.serial, no_token=args.no_token)
