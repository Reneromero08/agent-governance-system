#!/usr/bin/env python3
"""Fast, side-effect-free checks for staged Lab payload."""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(BOOTSTRAP_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_REPO_ROOT))

from CAPABILITY.TOOLS.utilities.lab_scope import (
    PathClass,
    ScopeViolation,
    classify_paths,
    parse_name_status_z,
    staged_paths,
)


REPO_ROOT = Path(__file__).resolve().parents[3]


def git_blob(path: str, revision: str | None = None) -> bytes | None:
    object_name = f":{path}" if revision is None else f"{revision}:{path}"
    result = subprocess.run(
        ["git", "show", object_name], cwd=REPO_ROOT, capture_output=True, check=False
    )
    # Deleted paths have no stage-zero blob and need no content validation.
    return result.stdout if result.returncode == 0 else None


def _non_r100_paths(raw: bytes) -> set[str]:
    """Return destination paths from `-z --name-status -M` excluding byte-identical R100 renames."""
    tokens = [t.decode("utf-8", errors="surrogateescape") for t in raw.split(b"\0") if t]
    out: set[str] = set()
    i = 0
    while i < len(tokens):
        status = tokens[i]
        i += 1
        if status.startswith(("R", "C")):
            if i + 1 >= len(tokens):
                break
            _old, new = tokens[i], tokens[i + 1]
            i += 2
            if status != "R100":
                out.add(new)
        else:
            if i >= len(tokens):
                break
            path = tokens[i]
            i += 1
            if not status.startswith("D"):
                out.add(path)
    return out


def check(
    paths: Sequence[str],
    *,
    revision: str | None = None,
    content_paths: set[str] | None = None,
) -> tuple[str, ...]:
    scope = classify_paths(paths)
    if scope.route != PathClass.LAB_PAYLOAD:
        raise ScopeViolation(
            f"focused Lab checks require LAB_PAYLOAD, got {scope.route.value if scope.route else 'EMPTY'}"
        )
    errors: list[str] = []
    for path in scope.paths[PathClass.LAB_PAYLOAD]:
        if content_paths is not None and path not in content_paths:
            continue
        if not (path.endswith(".py") or path.endswith(".json")):
            continue
        content = git_blob(path, revision)
        if content is None:
            continue
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            continue
        try:
            if path.endswith(".py"):
                ast.parse(text, filename=path)
            elif path.endswith(".json"):
                json.loads(text)
        except (SyntaxError, ValueError) as exc:
            errors.append(f"{path}: {exc}")
    return tuple(errors)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base")
    parser.add_argument("--head")
    args = parser.parse_args(argv)
    try:
        if bool(args.base) != bool(args.head):
            parser.error("--base and --head must be provided together")
        if args.base:
            result = subprocess.run(
                ["git", "diff", "--name-status", "-z", "--find-renames", f"{args.base}..{args.head}", "--"],
                cwd=REPO_ROOT,
                capture_output=True,
                check=False,
            )
            if result.returncode:
                raise ScopeViolation("cannot read requested Lab validation range")
            paths = parse_name_status_z(result.stdout)
            content_paths = _non_r100_paths(result.stdout)
            revision = args.head
        else:
            result = subprocess.run(
                ["git", "diff", "--cached", "--name-status", "-z", "--find-renames", "--"],
                cwd=REPO_ROOT,
                capture_output=True,
                check=False,
            )
            paths = staged_paths()
            content_paths = _non_r100_paths(result.stdout) if result.returncode == 0 else None
            revision = None
        if not paths:
            print("[LAB] No staged payload to check.")
            return 0
        errors = check(paths, revision=revision, content_paths=content_paths)
    except ScopeViolation as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if errors:
        print("[LAB] Focused staged checks failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print(f"[LAB] Focused staged checks passed ({len(set(paths))} paths).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
