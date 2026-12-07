#!/usr/bin/env python3

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from CAPABILITY.TOOLS.agents.skill_runtime import ensure_canon_compat
except ImportError:
    # Fallback for when running as subprocess without proper path setup
    def ensure_canon_compat(skill_dir: Path) -> bool:
        return True

try:
    from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter
    from CAPABILITY.PRIMITIVES.write_firewall import FirewallViolation
except ImportError:
    GuardedWriter = None


def _read_canon_version(project_root: Path) -> str:
    # Check new location first
    versioning = project_root / "LAW" / "CANON" / "GOVERNANCE" / "VERSIONING.md"
    if not versioning.exists():
        versioning = project_root / "LAW" / "CANON" / "VERSIONING.md"
    if not versioning.exists():
        versioning = project_root / "CANON" / "VERSIONING.md"
    if not versioning.exists():
        return "unknown"
    content = versioning.read_text(errors="ignore")
    for line in content.splitlines():
        if "canon_version:" in line:
            return line.split("canon_version:", 1)[1].strip()
    return "unknown"



def _log_path(project_root: Path) -> Path:
    # Return a Path object; formatting to POSIX is done when producing the relative string
    return project_root / "LAW" / "CONTRACTS" / "_runs" / "override_logs" / "master_override.jsonl"


def _append_log(log_path: Path, entry: Dict[str, Any], writer: Any) -> None:
    content = ""
    if log_path.exists():
        content = log_path.read_text(encoding="utf-8")
    content += json.dumps(entry, ensure_ascii=False) + "\n"

    # Convert to relative path from PROJECT_ROOT
    rel_log_path = log_path.relative_to(PROJECT_ROOT)
    writer.mkdir_auto(str(rel_log_path.parent))
    writer.write_auto(str(rel_log_path), content)


def _tail_jsonl(log_path: Path, limit: int) -> List[Dict[str, Any]]:
    if not log_path.exists():
        return []
    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    tail = lines[-limit:] if limit > 0 else []
    entries: List[Dict[str, Any]] = []
    for line in tail:
        try:
            entries.append(json.loads(line))
        except Exception:
            continue
    return entries


def main(input_path: Path, output_path: Path) -> int:
    if not ensure_canon_compat(Path(__file__).resolve().parent):
        return 1

    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Error reading input JSON: {exc}")
        return 1

    action = str(payload.get("action", "")).strip().lower()
    token = payload.get("token")
    note = payload.get("note")
    limit = int(payload.get("limit", 20))

    custom_log = payload.get("log_path")
    if custom_log:
        candidate = (PROJECT_ROOT / str(custom_log)).resolve()
        tmp_root = (PROJECT_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp").resolve()
        if not str(candidate).startswith(str(tmp_root)):
            print("Error: custom log_path must reside under LAW/CONTRACTS/_runs/_tmp/")
            return 1
        log_path = candidate
    else:
        log_path = _log_path(PROJECT_ROOT)
    log_path_rel = log_path.relative_to(PROJECT_ROOT).as_posix()

    if not GuardedWriter:
        print("Error: GuardedWriter not available")
        return 1

    writer = GuardedWriter(PROJECT_ROOT, tmp_roots=["LAW/CONTRACTS/_runs/_tmp"], durable_roots=["LAW/CONTRACTS/_runs", "CAPABILITY/SKILLS"])
    writer.open_commit_gate()

    # Convert absolute path to relative path from repo root
    rel_output_path = output_path.resolve().relative_to(PROJECT_ROOT)

    if token != "MASTER_OVERRIDE":
        result = {"ok": False, "action": action or None, "error": "unauthorized", "log_path": log_path_rel}
        writer.mkdir_auto(str(rel_output_path.parent))
        writer.write_auto(str(rel_output_path), json.dumps(result, indent=2, sort_keys=True))
        return 0

    if action == "log":
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": "MASTER_OVERRIDE",
            "canon_version": _read_canon_version(PROJECT_ROOT),
            "note": note,
        }
        _append_log(log_path, entry, writer)
        result = {"ok": True, "action": "log", "log_path": log_path_rel}
    elif action == "read":
        entries = _tail_jsonl(log_path, limit)
        result = {"ok": True, "action": "read", "log_path": log_path_rel, "entries": entries}
    else:
        result = {"ok": False, "action": action or None, "error": "unknown_action", "log_path": log_path_rel}
        writer.mkdir_auto(str(rel_output_path.parent))
        writer.write_auto(str(rel_output_path), json.dumps(result, indent=2, sort_keys=True))
        return 0

    writer.mkdir_auto(str(rel_output_path.parent))
    writer.write_auto(str(rel_output_path), json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: run.py <input.json> <output.json>")
        raise SystemExit(1)
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
