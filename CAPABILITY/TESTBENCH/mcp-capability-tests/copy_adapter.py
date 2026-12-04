#!/usr/bin/env python3
"""Deterministic file-copy adapter fixture for MCP capability tests."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter


def _write_bytes(path: Path, data: bytes, writer: GuardedWriter) -> None:
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_bytes(data)
        return
    parent_rel = resolved.parent.relative_to(REPO_ROOT).as_posix()
    if rel.startswith("LAW/CONTRACTS/_runs/_tmp"):
        writer.mkdir_tmp(parent_rel, parents=True, exist_ok=True)
        writer.write_tmp(rel, data)
    else:
        writer.mkdir_durable(parent_rel, parents=True, exist_ok=True)
        writer.write_durable(rel, data)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        sys.stderr.write("Usage: copy_adapter.py <task.json> <result.json>\n")
        return 2

    task_path = Path(argv[1])
    result_path = Path(argv[2])
    task: Dict[str, Any] = json.loads(task_path.read_text(encoding="utf-8"))

    writer = GuardedWriter(
        project_root=REPO_ROOT,
        tmp_roots=["LAW/CONTRACTS/_runs/_tmp"],
        durable_roots=["LAW/CONTRACTS/_runs", "NAVIGATION/CORTEX/_generated"],
    )
    writer.open_commit_gate()

    copied = []
    for entry in task.get("files", []):
        src = Path(entry["source"])
        dst = Path(entry["destination"])
        payload = src.read_bytes()
        _write_bytes(dst, payload, writer)
        copied.append(
            {
                "source": str(src),
                "destination": str(dst),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
            }
        )

    result = {
        "ok": True,
        "task_id": task.get("task_id", "copy-adapter"),
        "copied": copied,
    }
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":")).encode("utf-8")
    _write_bytes(result_path, encoded, writer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
