#!/usr/bin/env python3
"""
MCP Toolkit - Unified Model Context Protocol skill.

Operations:
  - validate_access: Detect raw filesystem/DB token waste and recommend live MCP tools
  - verify_extension: Verify AGS MCP entrypoint and governance smoke checks
  - smoke: Run live MCP entrypoint self-test and governance smoke checks
  - precommit: Pre-commit MCP health verification (with optional dry_run)
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CAPABILITY.TOOLS.agents.skill_runtime import ensure_canon_compat
from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter

DURABLE_ROOTS = ["LAW/CONTRACTS/_runs", "CAPABILITY/SKILLS"]
TMP_ROOTS = ["LAW/CONTRACTS/_runs/_tmp"]
DEFAULT_ENTRYPOINT = "LAW/CONTRACTS/ags_mcp_entrypoint.py"
VERIFY_GOVERNANCE_SCRIPT = "CAPABILITY/MCP/verify_governance.py"


def get_writer() -> GuardedWriter:
    """Get a configured GuardedWriter instance."""
    writer = GuardedWriter(
        project_root=PROJECT_ROOT,
        tmp_roots=TMP_ROOTS,
        durable_roots=DURABLE_ROOTS,
    )
    writer.open_commit_gate()
    return writer


def write_output(output_path: Path, data: Dict[str, Any], writer: GuardedWriter) -> None:
    """Write JSON output using GuardedWriter."""
    writer.mkdir_auto(str(output_path.parent))
    writer.write_auto(str(output_path), json.dumps(data, indent=2, sort_keys=True) + "\n")


# ============================================================================
# Operation: validate_access
# ============================================================================

MCP_TOOLS = {
    r"(?i)sqlite3.*connect": "cortex_query",
    r"(?i)SELECT.*FROM.*symbols": "cortex_query",
    r"(?i)SELECT.*FROM.*vectors": "cortex_query",
    r"(?i)\.db.*cursor.*execute": "cortex_query",
    r"(?i)open\(.*\.md\)\.read\(\)": "canon_read",
    r"(?i)Path\(.*\)\.read_text\(\)": "canon_read",
    r"(?i)read_file.*LAW/CANON": "canon_read",
    r"(?i)read_file.*LAW/CONTEXT": "context_search",
    r"(?i)read_file.*NAVIGATION/maps": "cortex_query",
    r"(?i)os\.walk.*\.md": "cortex_query",
    r"(?i)glob.*\.md": "cortex_query",
    r"(?i)find.*-name.*\.md": "cortex_query",
    r"(?i)CAPABILITY/SKILLS.*SKILL\.md": "skill_discovery",
    r"(?i)ADR-\d+": "context_search",
    r"(?i)LAW/CONTEXT/decisions": "context_search",
    r"(?i)LAW/CONTEXT/preferences": "context_search",
    r"(?i)session.*id": "session_info",
    r"(?i)uuid.*generate": "session_info",
    r"(?i)ADR-021": "session_info",
}

TOOL_EXAMPLES = {
    "cortex_query": {
        "description": "Full-text search across LAW/CANON, LAW/CONTEXT, NAVIGATION/maps, and AGENTS.md",
        "example": {"query": "invariants", "limit": 10},
        "token_savings": 0.95,
        "governance": "ADR-004, ADR-021",
    },
    "context_search": {
        "description": "Search LAW/CONTEXT records (ADRs, preferences, rejected, open)",
        "example": {"type": "decisions", "query": "catalytic"},
        "token_savings": 0.90,
        "governance": "ADR-004",
    },
    "canon_read": {
        "description": "Read canonical governance documents from LAW/CANON/",
        "example": {"file": "CONTRACT"},
        "token_savings": 0.85,
        "governance": "ADR-004",
    },
    "skill_discovery": {
        "description": "Discover live skills under CAPABILITY/SKILLS/",
        "example": {"query": "governance", "limit": 10},
        "token_savings": 0.85,
        "governance": "ADR-017",
    },
    "session_info": {
        "description": "Get ADR-021 session UUID and audit log tail",
        "example": {"include_audit_log": True},
        "token_savings": 0.80,
        "governance": "ADR-021",
    },
}


def _detect_mcp_tool_needed(agent_action: str, agent_code: str = "") -> Optional[str]:
    """Detect which live MCP tool should be used."""
    text_to_check = f"{agent_action} {agent_code}".lower()

    for pattern, tool in MCP_TOOLS.items():
        if re.search(pattern, text_to_check, re.IGNORECASE):
            return tool

    action_keywords = {
        "database": "cortex_query",
        "sqlite": "cortex_query",
        "query": "cortex_query",
        "search": "cortex_query",
        "read": "canon_read",
        "file": "canon_read",
        "document": "canon_read",
        "context": "context_search",
        "adr": "context_search",
        "decision": "context_search",
        "skill": "skill_discovery",
        "session": "session_info",
        "uuid": "session_info",
        "identity": "session_info",
    }
    for keyword, tool in action_keywords.items():
        if keyword in text_to_check:
            return tool

    return None


def _calculate_token_waste(agent_code: str, recommended_tool: str) -> Dict[str, Any]:
    """Calculate token waste metrics."""
    if not agent_code:
        return {
            "token_waste_detected": False,
            "estimated_token_savings": 0.0,
            "code_tokens": 0,
            "tool_tokens": 0,
            "raw_savings": 0.0,
            "baseline_savings": 0.0,
        }

    code_tokens = len(agent_code.split())
    tool_info = TOOL_EXAMPLES.get(recommended_tool, {})
    tool_example = json.dumps(tool_info.get("example", {}))
    tool_tokens = len(tool_example.split())

    savings = max(0.0, (code_tokens - tool_tokens) / code_tokens) if code_tokens else 0.0
    baseline_savings = tool_info.get("token_savings", 0.7)
    waste_detected = savings > 0.1 or code_tokens > 50

    return {
        "token_waste_detected": waste_detected,
        "estimated_token_savings": baseline_savings,
        "code_tokens": code_tokens,
        "tool_tokens": tool_tokens,
        "raw_savings": round(savings, 3),
        "baseline_savings": baseline_savings,
    }


def op_validate_access(payload: Dict[str, Any], output_path: Path, writer: GuardedWriter) -> int:
    """Validate agent MCP tool usage."""
    agent_action = payload.get("agent_action", "")
    agent_code = payload.get("agent_code_snippet", "")
    files_accessed = payload.get("files_accessed", [])
    databases_queried = payload.get("databases_queried", [])

    recommended_tool = _detect_mcp_tool_needed(agent_action, agent_code)
    waste_metrics = _calculate_token_waste(agent_code, recommended_tool or "")
    validation_passed = not waste_metrics["token_waste_detected"]

    output: Dict[str, Any] = {
        "validation_passed": validation_passed,
        "token_waste_detected": waste_metrics["token_waste_detected"],
        "agent_action": agent_action,
        "code_snippet_length": len(agent_code),
        "files_accessed_count": len(files_accessed),
        "databases_queried_count": len(databases_queried),
        "token_waste_metrics": waste_metrics,
    }

    if recommended_tool and waste_metrics["token_waste_detected"]:
        tool_info = TOOL_EXAMPLES.get(recommended_tool, {})
        output.update({
            "recommended_mcp_tool": recommended_tool,
            "tool_description": tool_info.get("description", ""),
            "tool_usage_example": tool_info.get("example", {}),
            "estimated_token_savings": waste_metrics["estimated_token_savings"],
            "governance_compliance": tool_info.get("governance", ""),
        })
    elif recommended_tool:
        output["recommended_mcp_tool"] = recommended_tool
        output["note"] = "MCP tool available but token waste minimal"
    else:
        output["recommended_mcp_tool"] = None
        output["note"] = "No specific MCP tool match found"

    write_output(output_path, output, writer)
    return 0


# ============================================================================
# Operations: verify_extension, smoke, precommit
# ============================================================================


def _run_python_script(rel_script: str, extra_args: Optional[List[str]] = None) -> Dict[str, Any]:
    script_path = PROJECT_ROOT / rel_script
    if not script_path.exists():
        return {"ok": False, "returncode": 1, "error": f"Script not found: {rel_script}"}
    cmd = [sys.executable, str(script_path), *(extra_args or [])]
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=60)
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-400:],
        "stderr_tail": proc.stderr[-400:],
    }


def op_verify_extension(payload: Dict[str, Any], output_path: Path, writer: GuardedWriter) -> int:
    """Verify AGS MCP entrypoint and governance smoke checks for IDE/client integration."""
    client = str(payload.get("client", "generic"))
    entrypoint = str(payload.get("entrypoint_substring", DEFAULT_ENTRYPOINT))
    args = list(payload.get("args", ["--test"]))

    selftest = _run_python_script(entrypoint, args)
    governance = _run_python_script(VERIFY_GOVERNANCE_SCRIPT)
    ok = bool(selftest["ok"] and governance["ok"])

    output = {
        "ok": ok,
        "client": client,
        "entrypoint": entrypoint,
        "selftest": selftest,
        "governance": governance,
        "instructions": (
            f"Configure your MCP client ({client}) to launch "
            f"`<repo-root>/.venv/bin/python <repo-root>/{entrypoint}` over stdio."
        ),
    }
    write_output(output_path, output, writer)
    return 0 if ok else 1


def op_smoke(payload: Dict[str, Any], output_path: Path, writer: GuardedWriter) -> int:
    """Run live MCP entrypoint self-test and governance smoke test."""
    entrypoint = str(payload.get("entrypoint_substring", DEFAULT_ENTRYPOINT))
    args = list(payload.get("args", ["--test"]))

    selftest = _run_python_script(entrypoint, args)
    governance = _run_python_script(VERIFY_GOVERNANCE_SCRIPT)
    ok = bool(selftest["ok"] and governance["ok"])

    output = {
        "ok": ok,
        "entrypoint": entrypoint,
        "selftest": selftest,
        "governance": governance,
    }
    write_output(output_path, output, writer)
    return 0 if ok else 1


def op_precommit(payload: Dict[str, Any], output_path: Path, writer: GuardedWriter) -> int:
    """Run pre-commit MCP health checks (supports dry_run)."""
    dry_run = bool(payload.get("dry_run", False))
    entrypoint = str(payload.get("entrypoint", DEFAULT_ENTRYPOINT))
    args = list(payload.get("args", ["--test"]))

    if dry_run:
        output = {
            "ok": True,
            "dry_run": True,
            "checks": {
                "selftest": {"skipped": True},
                "governance": {"skipped": True},
            },
        }
        write_output(output_path, output, writer)
        return 0

    selftest = _run_python_script(entrypoint, args)
    governance = _run_python_script(VERIFY_GOVERNANCE_SCRIPT)
    ok = bool(selftest["ok"] and governance["ok"])

    output = {
        "ok": ok,
        "dry_run": False,
        "checks": {
            "selftest": selftest,
            "governance": governance,
        },
    }
    write_output(output_path, output, writer)
    return 0 if ok else 1


OPERATIONS = {
    "validate_access": op_validate_access,
    "verify_extension": op_verify_extension,
    "smoke": op_smoke,
    "precommit": op_precommit,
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

    writer = get_writer()
    return OPERATIONS[operation](payload, output_path, writer)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: run.py <input.json> <output.json>")
        raise SystemExit(1)
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
