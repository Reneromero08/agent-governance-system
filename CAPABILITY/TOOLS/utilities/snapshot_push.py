"""Bind a staging-independent push to a literal, fast-forward origin/main range."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

from CAPABILITY.TOOLS.utilities.pre_push_guard import PushRef, ZERO_SHA, parse_push_refs

ROOT = Path(__file__).resolve().parents[3]
MAIN = "refs/heads/main"
TRACKING = "refs/remotes/origin/main"


def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", "--no-replace-objects", *args], cwd=ROOT, text=True
    ).strip()


def receipt_path(pin: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{40}\.\.[0-9a-f]{40}", pin):
        raise ValueError("Invalid snapshot receipt name")
    return ROOT / "LAW/CONTRACTS/_runs/snapshots" / (pin + ".json")


def validate(pin: str, refs: tuple[PushRef, ...], remote: str, url: str) -> None:
    """Check Git's advertised base and actual update, independent of the index."""
    if not re.fullmatch(r"[0-9a-f]{40}\.\.[0-9a-f]{40}", pin):
        raise ValueError("Snapshot requires full lowercase BASE..TIP commit IDs")
    base, tip = pin.split("..")
    if ZERO_SHA in (base, tip) or base == tip:
        raise ValueError("Snapshot requires two distinct existing commits")
    if refs != (PushRef(tip, tip, MAIN, base),):
        raise ValueError("Expected one literal snapshot tip to main at the pinned remote base")
    if remote != "origin" or not url or git("remote", "get-url", "--push", "--all", "origin") != url:
        raise ValueError("Snapshot requires a single origin push destination")
    if git("remote", "get-url", "origin") != url:
        raise ValueError("Origin fetch and push destinations differ")
    if (git("rev-parse", "--is-shallow-repository") != "false" or git("replace", "-l")
            or "GIT_GRAFT_FILE" in os.environ or os.path.lexists(ROOT / git("rev-parse", "--git-path", "info/grafts"))):
        raise ValueError("Snapshot requires complete, unsubstituted history")
    if git("rev-parse", "--verify", TRACKING) != base:
        raise ValueError("Stale origin/main tracking ref")
    if git("symbolic-ref", "HEAD") != MAIN:
        raise ValueError("Expected local main")
    if git("cat-file", "-t", tip) != "commit":
        raise ValueError("Snapshot tip must be a commit")
    if git("merge-base", base, tip) != base or git("merge-base", tip, MAIN) != tip:
        raise ValueError("Expected a fast-forward from the pinned base through the tip to local main")


if __name__ == "__main__":
    try:
        pin, remote, url = sys.argv[1:]
        validate(pin, parse_push_refs(sys.stdin.read()), remote, url)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Snapshot push blocked: {exc}")
