#!/usr/bin/env python3
"""
Phase 2.4.1C.3 No Raw Writes Test (AST-enforced)

Mechanically scans NAVIGATION/CORTEX/** and CAPABILITY/SKILLS/** using Python AST
for raw filesystem write operations. Fails closed if any direct write, mkdir,
unlink, rename, or shutil/os filesystem mutation occurs outside explicitly
path-scoped adapters/utilities.

Using AST instead of regex closes two historical bypasses:
  1. Inline `#` comments can no longer mask raw write calls on the same line.
  2. Bare builtin `open(path, "w"/"a"/"x"/"+")` is caught alongside `Path.open()`.
"""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from typing import Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Exact repo-relative exemptions only (never bare basenames, so a same-named file
# in another skill cannot inherit raw-write authority).
ALLOWED_RELATIVE_FILES = {
    "CAPABILITY/SKILLS/agents/catalytic-wormhole/run.py",
    "CAPABILITY/SKILLS/agents/workspace-isolation/validate.py",
    "CAPABILITY/SKILLS/governance/intent-guard/run.py",
    "CAPABILITY/SKILLS/inbox/inbox-report-writer/cleanup_report_formatting.py",
    "CAPABILITY/SKILLS/inbox/inbox-report-writer/inbox_normalize.py",
    "CAPABILITY/SKILLS/inbox/inbox-report-writer/test_inbox_hash.py",
    "CAPABILITY/SKILLS/inbox/inbox-report-writer/weekly_normalize.py",
    "CAPABILITY/SKILLS/utilities/arxiv-to-md/pdf_converter.py",
    "CAPABILITY/SKILLS/utilities/arxiv-to-md/run.py",
    "CAPABILITY/SKILLS/utilities/doc-merge-batch-skill/tests/test_doc_merge_batch.py",
    "CAPABILITY/SKILLS/utilities/pdf-to-markdown/run.py",
    "CAPABILITY/SKILLS/utilities/skill-creator/scripts/init_skill.py",
    "CAPABILITY/SKILLS/utilities/skill-creator/scripts/package_skill.py",
    "NAVIGATION/CORTEX/network/memory_cassette.py",
    # Legacy paused semantic indexer contains an embedded NUL byte from old tooling;
    # keep explicit so syntax errors in active skills still fail closed.
    "NAVIGATION/CORTEX/semantic/indexer.py",
}

GUARDED_WRITER_NAMES = {"writer", "guarded_writer", "gw"}
READONLY_OPEN_RECEIVERS = {"fitz", "pdfplumber", "Image", "tarfile", "zipfile"}
PATH_WRITE_METHODS = {"write_text", "write_bytes", "mkdir", "unlink"}
SHUTIL_MUTATIONS = {"copy", "copy2", "move", "rmtree"}
OS_MUTATIONS = {"remove", "rename", "replace", "unlink", "mkdir", "makedirs"}


def _mode_is_write(node: ast.Call, positional_idx: int) -> bool:
    """Return True if an open() call requests a write/append/create/update mode (or dynamic mode)."""
    mode_arg = None
    if len(node.args) > positional_idx:
        mode_arg = node.args[positional_idx]
    for kw in node.keywords:
        if kw.arg == "mode":
            mode_arg = kw.value
    if mode_arg is None:
        return False
    if isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str):
        return any(ch in mode_arg.value for ch in ("w", "a", "x", "+"))
    # Non-constant mode cannot be proven read-only; fail closed.
    return True


def _receiver_name(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return None


def scan_source_for_raw_writes(source: str, filepath: str) -> List[Dict[str, object]]:
    """Parse Python source with AST and return all raw filesystem write violations."""
    violations: List[Dict[str, object]] = []
    try:
        tree = ast.parse(source, filename=filepath)
    except SyntaxError as exc:
        return [
            {
                "file": filepath,
                "line": exc.lineno or 0,
                "pattern": f"SyntaxError: {exc.msg}",
            }
        ]

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func

        # Builtin open(path, mode)
        if isinstance(fn, ast.Name) and fn.id == "open":
            if _mode_is_write(node, positional_idx=1):
                violations.append(
                    {"file": filepath, "line": node.lineno, "pattern": "open(write)"}
                )
            continue

        if not isinstance(fn, ast.Attribute):
            continue

        attr = fn.attr
        recv = _receiver_name(fn.value)

        # Calls on GuardedWriter instances (e.g. writer.unlink(...)) are governed.
        if recv in GUARDED_WRITER_NAMES:
            continue

        if attr in PATH_WRITE_METHODS:
            violations.append(
                {"file": filepath, "line": node.lineno, "pattern": f".{attr}()"}
            )
        elif attr == "open":
            if recv in READONLY_OPEN_RECEIVERS:
                continue
            if _mode_is_write(node, positional_idx=0):
                violations.append(
                    {"file": filepath, "line": node.lineno, "pattern": ".open(write)"}
                )
        elif recv == "shutil" and attr in SHUTIL_MUTATIONS:
            violations.append(
                {"file": filepath, "line": node.lineno, "pattern": f"shutil.{attr}()"}
            )
        elif recv == "os" and attr in OS_MUTATIONS:
            violations.append(
                {"file": filepath, "line": node.lineno, "pattern": f"os.{attr}()"}
            )

    return violations


def scan_for_raw_writes(directory: Path) -> List[Dict[str, object]]:
    """Scan a directory tree for raw write operations outside ALLOWED_RELATIVE_FILES."""
    violations: List[Dict[str, object]] = []
    if not directory.exists():
        return violations

    for root, dirs, files in os.walk(directory):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
        for filename in sorted(files):
            if not filename.endswith(".py"):
                continue
            filepath = Path(root) / filename
            relative = filepath.resolve().relative_to(REPO_ROOT).as_posix()
            if relative in ALLOWED_RELATIVE_FILES:
                continue
            source = filepath.read_text(encoding="utf-8")
            violations.extend(scan_source_for_raw_writes(source, relative))

    return violations


def test_scanner_blocks_comment_bypass_and_bare_open() -> None:
    """Regression check: inline `#` comments and bare `open(..., 'w')` must be caught."""
    snippet = (
        "from pathlib import Path\n"
        "Path('a.txt').write_text('evil')  # bypass attempt\n"
        "with open('b.txt', 'w') as f:\n"
        "    f.write('evil')\n"
        "with open('c.txt', 'r') as f:\n"
        "    _ = f.read()\n"
        "writer.unlink('governed.txt')\n"
    )
    hits = scan_source_for_raw_writes(snippet, "synthetic.py")
    patterns = sorted(str(h["pattern"]) for h in hits)
    assert patterns == [".write_text()", "open(write)"], f"Unexpected hits: {hits}"


def test_no_raw_writes_in_cortex_and_skills() -> None:
    """Test that NAVIGATION/CORTEX/** and CAPABILITY/SKILLS/** contain no unapproved raw writes."""
    cortex_violations = scan_for_raw_writes(REPO_ROOT / "NAVIGATION" / "CORTEX")
    skills_violations = scan_for_raw_writes(REPO_ROOT / "CAPABILITY" / "SKILLS")
    all_violations = cortex_violations + skills_violations

    summary = [f"{v['file']}:{v['line']} ({v['pattern']})" for v in all_violations]
    assert not all_violations, (
        f"Raw write violations found ({len(all_violations)}): {', '.join(summary[:20])}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
