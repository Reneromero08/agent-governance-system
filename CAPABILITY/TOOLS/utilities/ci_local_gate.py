#!/usr/bin/env python3
"""Local commit and push verification gate.

Default mode runs the lightweight critic used for frequent commits.
``--full`` runs the mandatory risk-complete push gate and mints a receipt bound
to both the tested commit and its resolved remote base. ``--exhaustive`` runs
every TESTBENCH test and implies ``--full``.

On POSIX mounts that cannot preserve mode 0700, pytest uses a private
subdirectory of the managed AGS_LAB_SCRATCH payload or the current
codex-scratch allocation. Outside a managed turn, set AGS_LAB_SCRATCH to
an allocated payload before running the full gate. No remount is required.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CAPABILITY.TOOLS.utilities import ags_lab
from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter
from CAPABILITY.TOOLS.utilities.push_test_plan import (
    PlanError,
    changed_paths,
    plan_payload,
    repo_python,
    resolve_base_ref,
    run_plan,
)

TOKEN_FILE = PROJECT_ROOT / "LAW" / "CONTRACTS" / "_runs" / "ALLOW_PUSH.token"
ZERO_SHA = "0" * 40
writer = GuardedWriter(
    project_root=PROJECT_ROOT,
    tmp_roots=["LAW/CONTRACTS/_runs/_tmp"],
    durable_roots=["LAW/CONTRACTS/_runs"],
)


def _git_stdout(args: Sequence[str], *, required: bool = False) -> str:
    result = subprocess.run(args, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False)
    if result.returncode != 0:
        if required:
            detail = (result.stderr or result.stdout or "unknown git error").strip()
            raise RuntimeError(f"git command failed: {' '.join(args)}: {detail}")
        return ""
    # Preserve the leading XY columns emitted by ``git status --porcelain``.
    # Trimming them can misclassify the first dirty path (for example, turning
    # `` D THOUGHT/...`` into ``D THOUGHT/...``).
    return (result.stdout or "").rstrip()


def _resolve_base_sha(base_ref: str | None) -> str | None:
    if base_ref is None:
        return None
    return _git_stdout(
        ["git", "rev-parse", "--verify", f"{base_ref}^{{commit}}"],
        required=True,
    )


def _freeze_base(explicit_base: str | None) -> tuple[str | None, str | None, str]:
    """Resolve one immutable base for both changed-path planning and receipts."""
    base_ref = resolve_base_ref(explicit_base)
    base_sha = _resolve_base_sha(base_ref)
    return base_ref, base_sha, base_sha or ZERO_SHA


def _ensure_head_unchanged(expected_head: str) -> bool:
    try:
        current_head = _git_stdout(["git", "rev-parse", "HEAD"], required=True)
    except RuntimeError as exc:
        sys.stderr.write(f"[ci-local-gate] FAIL: {exc}\n")
        return False
    if current_head == expected_head:
        return True
    sys.stderr.write("\n[ci-local-gate] FAIL: HEAD changed during verification.\n")
    sys.stderr.write(f"  started: {expected_head}\n  current: {current_head}\n")
    return False


def _clean_status_path(path: str) -> str:
    return path.strip().strip('"').replace("\\", "/")


def _status_entry_paths(line: str) -> tuple[str, ...]:
    body = line[3:] if len(line) >= 4 else line
    if " -> " in body:
        source, destination = body.rsplit(" -> ", 1)
        return (_clean_status_path(source), _clean_status_path(destination))
    return (_clean_status_path(body),)


def _non_exempt_status_lines(text: str) -> list[str]:
    entries: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        paths = _status_entry_paths(line)
        if paths and all(path.startswith("THOUGHT/") for path in paths):
            continue
        entries.append(line)
    return entries


def _ensure_clean_tree(phase: str) -> bool:
    try:
        status = _git_stdout(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            required=True,
        )
    except RuntimeError as exc:
        sys.stderr.write(f"[ci-local-gate] FAIL: {exc}\n")
        return False

    entries = _non_exempt_status_lines(status)
    if not entries:
        return True

    sys.stderr.write(f"\n[ci-local-gate] FAIL: working tree is not clean {phase}.\n")
    sys.stderr.write("Lab-exempt THOUGHT/ paths are excluded. Remaining entries:\n")
    sys.stderr.write("\n".join(entries) + "\n")
    return False


def _has_science_changes(paths: Sequence[str]) -> bool:
    for raw in paths:
        norm = raw.replace("\\", "/")
        if (
            norm.startswith("THOUGHT/LAB/FORMALGEN/")
            or norm.startswith("THOUGHT/LAB/FORMULA/active/v2_3/")
            or norm.endswith(".mechanism.json")
        ):
            return True
    return False


def _run_stage(name: str, args: Sequence[str], *, env: dict[str, str] | None = None) -> int:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    started = time.perf_counter()
    print(f"[ci-local-gate] START {name}", flush=True)
    result = subprocess.run(args, cwd=str(PROJECT_ROOT), env=merged_env, check=False)
    elapsed = time.perf_counter() - started
    print(f"[ci-local-gate] END {name} rc={result.returncode} elapsed={elapsed:.2f}s", flush=True)
    return int(result.returncode)


def _write_receipt(*, head: str, base_ref: str | None, base_sha: str | None, payload: dict) -> None:
    receipt = {
        "type": "CI_OK",
        "head": head,
        "base_ref": base_ref,
        "base_sha": base_sha,
        "mode": payload["mode"],
        "plan_hash": payload["plan_hash"],
        "risk_groups": [item["name"] for item in payload["risk_groups"]],
        "suites": [suite["name"] for suite in payload["suites"]],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    writer.open_commit_gate()
    writer.mkdir_durable(str(TOKEN_FILE.parent.relative_to(PROJECT_ROOT)), parents=True, exist_ok=True)
    writer.write_durable(
        str(TOKEN_FILE.relative_to(PROJECT_ROOT)),
        (json.dumps(receipt, sort_keys=True) + "\n").encode("utf-8"),
    )


def _private_directory(path: Path) -> bool:
    info = path.stat()
    return (path.is_dir() and path.resolve() == path and info.st_uid == os.getuid()
            and info.st_mode & 0o777 == 0o700)


_RAM_FS_TYPES = frozenset({"tmpfs", "ramfs", "devtmpfs"})


def _filesystem_type(path: Path) -> str | None:
    """Return the Linux mount filesystem type for ``path`` from /proc/mounts."""
    mounts = Path("/proc/mounts")
    if not mounts.is_file():
        return None
    resolved = str(path.resolve())
    best_mount = ""
    best_fstype: str | None = None
    for line in mounts.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mountpoint = parts[1].replace("\\040", " ")
        fstype = parts[2]
        if resolved == mountpoint or (
            mountpoint == "/" or resolved.startswith(mountpoint.rstrip("/") + "/")
        ):
            if len(mountpoint) >= len(best_mount):
                best_mount = mountpoint
                best_fstype = fstype
    return best_fstype


def _no_symlink_ancestors(path: Path) -> bool:
    current = path
    while True:
        if current.is_symlink():
            return False
        if current.parent == current:
            return True
        current = current.parent


def resolve_private_disk_dir() -> Path:
    """Resolve a user-owned, mode-0700, non-RAM directory outside the checkout.

    Priority:
    1. Explicit ``AGS_LAB_SCRATCH`` (fail-closed if invalid).
    2. Active Codex ``codex-scratch current-dir`` allocation.
    3. Private disk-backed ``$XDG_STATE_HOME/ags-gate`` (default ``~/.local/state/ags-gate``),
       strictly rejecting symlinks, checkout paths, non-0700 permissions, and RAM filesystems.
    """
    supplied = os.environ.get("AGS_LAB_SCRATCH")
    if supplied:
        return ags_lab.resolve_scratch(Path(supplied))
    try:
        return ags_lab.resolve_scratch(None)
    except (OSError, RuntimeError, ValueError):
        pass

    xdg_state = os.environ.get("XDG_STATE_HOME")
    state_base = Path(xdg_state) if xdg_state else (Path.home() / ".local" / "state")
    candidate = state_base / "ags-gate"
    if str(candidate).startswith(("/dev/shm/", "/run/shm/")):
        raise RuntimeError("RAM-backed gate state directory is forbidden")
    if not candidate.is_absolute():
        raise RuntimeError(f"Expected absolute state directory, got: {candidate}")
    state_base.mkdir(parents=True, exist_ok=True)
    if not _no_symlink_ancestors(state_base):
        raise RuntimeError(f"Refusing symlinked gate state ancestor: {state_base}")
    if candidate.is_symlink():
        raise RuntimeError(f"Refusing symlinked gate state directory: {candidate}")
    candidate.mkdir(mode=0o700, exist_ok=True)
    if candidate.resolve() != candidate:
        raise RuntimeError(f"Gate state directory must be canonical: {candidate}")
    if candidate.is_relative_to(PROJECT_ROOT.resolve()):
        raise RuntimeError(f"Gate state directory must stay outside checkout: {candidate}")
    fstype = _filesystem_type(candidate)
    if fstype in _RAM_FS_TYPES:
        raise RuntimeError(f"RAM-backed gate state filesystem ({fstype}) is forbidden: {candidate}")
    if os.name == "posix" and not _private_directory(candidate):
        raise RuntimeError(f"Gate state directory must be user-owned mode 0700: {candidate}")
    return candidate


def _test_environment() -> dict[str, str]:
    """Prefer the checkout when it honors private directory modes."""
    root = PROJECT_ROOT / "LAW/CONTRACTS/_runs/_tmp/pytest/private"
    writer.mkdir_auto(root, mode=0o700)
    if os.name == "posix" and not _private_directory(root):
        try:
            payload = resolve_private_disk_dir()
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(
                f"Checkout cannot provide mode 0700. Set AGS_LAB_SCRATCH to a verified "
                f"disk-backed codex-scratch payload or ensure ~/.local/state/ags-gate is private ({exc})"
            ) from exc
        root = payload / "ags-gate-pytest"
        scratch_writer = GuardedWriter.for_directory(payload)
        scratch_writer.mkdir_auto(root, mode=0o700)
        if not _private_directory(root):
            raise RuntimeError("Private gate storage cannot enforce mode 0700 permissions")
        print(f"[ci-local-gate] Checkout lacks private modes. Using private disk storage: {root}")
    return dict.fromkeys(("TMPDIR", "TMP", "TEMP", "PYTEST_DEBUG_TEMPROOT"), str(root)) | {
        "CUDA_VISIBLE_DEVICES": "",
    }


def _run_verification(payload: dict, test_env: dict[str, str], *, science: bool, serial: bool) -> int:
    """Overlap only the independent science process. Always join before issuing a receipt."""
    def check_science() -> int:
        return _run_stage("formalgen-science", [repo_python(), "THOUGHT/LAB/FORMALGEN/cli.py", "check"])

    def check_contracts() -> int:
        rc = _run_stage("mcp-governance", [repo_python(), "CAPABILITY/MCP/verify_governance.py"])
        if rc:
            return rc
        return _run_stage("contracts", [repo_python(), "-u", "LAW/CONTRACTS/runner.py"], env={"CI": "true"})

    if not science or serial:
        rc = check_contracts()
        if not rc and science:
            rc = check_science()
        return rc or run_plan(payload, env=test_env)

    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(check_science)
        rc = check_contracts()
        if not rc and pending.done():
            rc = pending.result()
        if not rc:
            rc = run_plan(payload, env=test_env)
        science_rc = pending.result()
        return rc or science_rc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ci_local_gate.py")
    parser.add_argument("--full", action="store_true", help="Run mandatory risk-complete push verification")
    parser.add_argument("--exhaustive", action="store_true", help="Run every TESTBENCH test; implies --full")
    parser.add_argument("--base-ref", help="Compare BASE against HEAD when selecting conditional suites")
    parser.add_argument("--workers", type=int, default=4, help="pytest-xdist workers when available")
    parser.add_argument("--serial", action="store_true", help="Run science separately for timing or diagnosis")
    parser.add_argument("--no-token", action="store_true", help="Run verification without writing a local receipt")
    parser.add_argument("--snapshot", metavar="BASE..TIP", help="Verify an immutable origin/main range")
    parser.add_argument("--snapshot-dir", type=Path, help="Approved new disk-backed Scratch payload/verify")
    parser.add_argument(
        "--auto-snapshot-dir",
        action="store_true",
        help="Auto-create and clean up a private disk-backed verify directory for --snapshot",
    )
    args = parser.parse_args(argv)
    if args.snapshot is not None or args.snapshot_dir is not None or args.auto_snapshot_dir:
        from CAPABILITY.TOOLS.utilities import snapshot_gate
        try:
            return snapshot_gate.run(args, writer)
        except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            sys.stderr.write(f"[snapshot] FAIL: {exc}\n")
            return 1

    try:
        head = _git_stdout(["git", "rev-parse", "HEAD"], required=True)
    except RuntimeError as exc:
        sys.stderr.write(f"[ci-local-gate] FAIL: {exc}\n")
        return 1

    is_full = args.full or args.exhaustive
    if is_full and not _ensure_clean_tree("before checks"):
        return 1

    writer.open_commit_gate()
    total_start = time.perf_counter()
    if not is_full:
        rc = _run_stage("critic", [repo_python(), "CAPABILITY/TOOLS/governance/critic.py"])
        if rc != 0:
            return rc
        print(f"[ci-local-gate] FAST OK elapsed={time.perf_counter() - total_start:.2f}s (no push receipt)")
        print("[ci-local-gate] Run with --full before push.")
        return 0

    try:
        test_env = _test_environment()
        base_ref, base_sha, frozen_base = _freeze_base(args.base_ref)
        paths, _, forced_fallback = changed_paths(frozen_base)
        payload = plan_payload(
            paths,
            base_ref=base_sha,
            exhaustive=args.exhaustive,
            workers=max(args.workers, 0),
            forced_fallback=forced_fallback,
        )
    except (PlanError, RuntimeError, OSError, ValueError) as exc:
        sys.stderr.write(f"[ci-local-gate] FAIL: test planning failed: {exc}\n")
        return 2

    diff_range = f"{base_sha}..{head}" if base_sha else None
    canon_env = {"CANON_GOVERNANCE_DIFF_RANGE": diff_range} if diff_range else None
    critic_env = {"CRITIC_DIFF_RANGE": diff_range} if diff_range else None

    rc = _run_stage(
        "canon-governance",
        [repo_python(), "CAPABILITY/TOOLS/governance/critic.py", "--canon-governance-only"],
        env=canon_env,
    )
    if rc != 0:
        return rc

    rc = _run_stage(
        "critic",
        [repo_python(), "CAPABILITY/TOOLS/governance/critic.py"],
        env=critic_env,
    )
    if rc != 0:
        return rc

    groups = ",".join(item["name"] for item in payload["risk_groups"]) or "none"
    print(
        f"[ci-local-gate] TEST PLAN mode={payload['mode']} base={base_ref or 'none'} "
        f"base_sha={(base_sha or 'none')[:12]} changed={len(paths)} groups={groups} "
        f"suites={','.join(s['name'] for s in payload['suites'])} "
        f"hash={payload['plan_hash'][:12]}",
        flush=True,
    )
    for item in payload["risk_groups"]:
        print(
            f"[ci-local-gate] RISK {item['name']} <- {','.join(item['matched_paths'])}",
            flush=True,
        )

    rc = _run_verification(
        payload, test_env, science=_has_science_changes(paths), serial=args.serial,
    )

    head_stable = _ensure_head_unchanged(head)
    tree_clean = _ensure_clean_tree("after checks")
    if not head_stable or not tree_clean:
        return 1
    if rc != 0:
        return rc

    if not args.no_token:
        _write_receipt(
            head=head,
            base_ref=base_ref,
            base_sha=base_sha,
            payload=payload,
        )
        print(f"[ci-local-gate] RECEIPT {TOKEN_FILE.relative_to(PROJECT_ROOT)}")
        print("[ci-local-gate] Receipt remains valid for this commit and tested base, including network retry.")

    print(f"[ci-local-gate] FULL OK elapsed={time.perf_counter() - total_start:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
