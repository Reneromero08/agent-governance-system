#!/usr/bin/env python3
"""
Cortex Toolkit - Unified CORTEX operations skill.

Consolidates: cas-integrity-check, cortex-summaries

Operations:
  - verify_cas: Check CAS directory integrity
  - summarize: Generate deterministic section summaries

Note: build and verify_system1 operations removed - cassette network
      now handles semantic search via NAVIGATION/CORTEX/cassettes/
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CAPABILITY.TOOLS.agents.skill_runtime import ensure_canon_compat

try:
    from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter
except ImportError:
    GuardedWriter = None

# Constants
DURABLE_ROOTS = [
    "LAW/CONTRACTS/_runs",
    "BUILD",
    "CAPABILITY/SKILLS",
]
TMP_ROOTS = ["LAW/CONTRACTS/_runs/_tmp"]


def get_writer() -> GuardedWriter:
    """Get a configured GuardedWriter instance."""
    if not GuardedWriter:
        raise RuntimeError("GuardedWriter not available")
    writer = GuardedWriter(project_root=PROJECT_ROOT, tmp_roots=TMP_ROOTS, durable_roots=DURABLE_ROOTS)
    writer.open_commit_gate()
    return writer


def write_output(output_path: Path, data: Dict[str, Any], writer: GuardedWriter) -> None:
    """Write JSON output using GuardedWriter."""
    writer.mkdir_auto(str(output_path.parent))
    writer.write_auto(str(output_path), json.dumps(data, indent=2, sort_keys=True) + "\n")


# ============================================================================
# Operation: verify_cas
# ============================================================================

def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def op_verify_cas(payload: Dict[str, Any], output_path: Path, writer: GuardedWriter) -> int:
    """Verify CAS directory integrity."""
    cas_root_str = payload.get("cas_root")
    if not isinstance(cas_root_str, str) or not cas_root_str.strip():
        write_output(output_path, {"status": "failure", "error": "MISSING_CAS_ROOT"}, writer)
        return 0

    cas_root = Path(cas_root_str)
    if not cas_root.is_absolute():
        cas_root = (PROJECT_ROOT / cas_root).resolve()

    if not cas_root.exists():
        write_output(output_path, {
            "status": "failure",
            "error": f"CAS_ROOT_NOT_FOUND: {cas_root}",
            "cas_root": str(cas_root)
        }, writer)
        return 0

    corrupt_blobs = []
    total_blobs = 0

    for file_path in cas_root.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.name.startswith("."):
            continue

        total_blobs += 1
        expected_hash = file_path.name
        if len(expected_hash) != 64:
            corrupt_blobs.append({"path": str(file_path), "reason": "invalid_filename_format"})
            continue

        try:
            actual_hash = _sha256_file(file_path)
        except Exception as exc:
            corrupt_blobs.append({"path": str(file_path), "reason": f"read_error: {exc}"})
            continue

        if actual_hash != expected_hash:
            corrupt_blobs.append({
                "path": str(file_path),
                "expected": expected_hash,
                "actual": actual_hash,
                "reason": "hash_mismatch"
            })

    status = "success" if not corrupt_blobs else "failure"
    result = {
        "status": status,
        "total_blobs": total_blobs,
        "corrupt_blobs": corrupt_blobs,
        "cas_root": str(cas_root)
    }
    write_output(output_path, result, writer)
    return 0


# ============================================================================
# Operation: summarize
# ============================================================================

def _safe_section_id_filename(section_id):
    safe_id = re.sub(r'[^\w\-_.]', '_', section_id)
    hash_suffix = hashlib.sha256(section_id.encode()).hexdigest()[:8]
    return f"{safe_id}_{hash_suffix}"


def _summarize_section(record, text):
    section_id = record.get("section_id", "")
    start_line = record.get("start_line", "")
    end_line = record.get("end_line", "")
    hash_val = record.get("hash", "")[:8] if record.get("hash") else ""

    source_header = f"source: {section_id}:{start_line}-{end_line}#{hash_val}"
    lines = text.strip().split('\n')
    processed_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped:
            if stripped.startswith('#'):
                content = stripped.lstrip('# ').strip()
                processed_lines.append(f"- {content}")
            elif stripped.startswith(('-', '*')):
                processed_lines.append(stripped)
            else:
                processed_lines.append(f"- {stripped}")

    return "\n".join([source_header] + processed_lines)


def op_summarize(payload: Dict[str, Any], output_path: Path, writer: GuardedWriter) -> int:
    """Generate deterministic section summaries."""
    record = payload.get("record") or {}
    slice_text = str(payload.get("slice_text") or "")

    safe_filename = _safe_section_id_filename(str(record.get("section_id") or ""))
    summary_md = _summarize_section(record, slice_text)
    summary_sha256 = hashlib.sha256(summary_md.encode("utf-8")).hexdigest()

    output = {
        "safe_filename": safe_filename,
        "summary_md": summary_md,
        "summary_sha256": summary_sha256,
    }
    write_output(output_path, output, writer)
    return 0


# ============================================================================
# Main dispatcher
# ============================================================================

OPERATIONS = {
    "verify_cas": op_verify_cas,
    "summarize": op_summarize,
}


def main(input_path: Path, output_path: Path) -> int:
    """Main entry point."""
    if not ensure_canon_compat(Path(__file__).resolve().parent):
        return 1

    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Error reading input JSON: {exc}")
        return 1

    operation = payload.get("operation")
    if not operation:
        print("Error: 'operation' field is required")
        return 1

    if operation not in OPERATIONS:
        print(f"Error: Unknown operation '{operation}'. Valid: {', '.join(OPERATIONS.keys())}")
        return 1

    try:
        writer = get_writer()
    except RuntimeError as exc:
        print(f"Error: {exc}")
        return 1

    return OPERATIONS[operation](payload, output_path, writer)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: run.py <input.json> <output.json>")
        raise SystemExit(1)
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
