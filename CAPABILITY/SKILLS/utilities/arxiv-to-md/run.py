#!/usr/bin/env python3
"""ADR-017 skill runner for arxiv-to-md."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[4]
SKILL_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CAPABILITY.TOOLS.agents.skill_runtime import ensure_canon_compat
from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter


def _write_result(output_path: Path, data: Dict[str, Any]) -> None:
    writer = GuardedWriter(project_root=PROJECT_ROOT)
    encoded = json.dumps(data, indent=2, sort_keys=True) + "\n"
    try:
        rel = output_path.resolve().relative_to(PROJECT_ROOT).as_posix()
        writer.mkdir_auto(str(Path(rel).parent))
        writer.write_auto(rel, encoded)
    except ValueError:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(encoded, encoding="utf-8")


def main(input_path: Path, output_path: Path) -> int:
    if not ensure_canon_compat(SKILL_DIR):
        return 1

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    source = str(payload.get("source") or payload.get("arxiv_id") or "").strip()
    out_dir = str(payload.get("output_dir") or "LAW/CONTRACTS/_runs/_tmp/arxiv_to_md")
    dry_run = bool(payload.get("dry_run", False))

    if not source:
        _write_result(output_path, {"ok": False, "error": "MISSING_SOURCE"})
        return 1

    if dry_run:
        _write_result(output_path, {
            "ok": True,
            "dry_run": True,
            "source": source,
            "output_dir": out_dir,
        })
        return 0

    if str(SKILL_DIR) not in sys.path:
        sys.path.insert(0, str(SKILL_DIR))
    import pdf_converter  # type: ignore

    target_dir = Path(out_dir)
    if not target_dir.is_absolute():
        target_dir = PROJECT_ROOT / target_dir
    out_file = pdf_converter.convert_to_markdown(
        source=source,
        output_dir=target_dir,
        force_method=payload.get("method"),
    )
    _write_result(output_path, {
        "ok": True,
        "dry_run": False,
        "source": source,
        "output_file": str(out_file),
    })
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: run.py <input.json> <output.json>")
        raise SystemExit(1)
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
