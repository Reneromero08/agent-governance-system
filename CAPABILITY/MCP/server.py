#!/usr/bin/env python3
"""
AGS MCP Server (Model Context Protocol, JSON-RPC 2.0 over stdio).

Provides governance access, canon reading, ADR/preference search, skill
discovery and execution, local Lab board tools and ADR-021 audit logging.

Launch via either:
    python LAW/CONTRACTS/ags_mcp_entrypoint.py
    python -m CAPABILITY.MCP.server
    python CAPABILITY/MCP/server.py
    python LAW/CONTRACTS/ags_mcp_entrypoint.py --test
"""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# Ensure repository root is importable even when executed directly as a script.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jsonschema import Draft7Validator

from CAPABILITY.MCP.primitives import MAX_RESULTS_PER_PAGE, clamp_limit
from CAPABILITY.MCP.protocol import _read_message, _write_framed_json, _write_jsonl
from CAPABILITY.MCP.validation import (
    CATALYTIC_ROOTS,
    DURABLE_ROOTS,
    FORBIDDEN_ROOTS,
    is_path_under_root,
    validate_jobspec_paths,
)
from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter
from NAVIGATION.CORTEX.network import resident_identity

# Re-export canonical path validation hook referenced by CMP-01 / ADR-038.
_validate_jobspec_paths = validate_jobspec_paths

CAPABILITY_ROOT = PROJECT_ROOT / "CAPABILITY"
LAW_ROOT = PROJECT_ROOT / "LAW"
NAVIGATION_ROOT = PROJECT_ROOT / "NAVIGATION"
SKILLS_DIR = CAPABILITY_ROOT / "SKILLS"
SCHEMAS_DIR = Path(__file__).resolve().parent / "schemas"
RUNS_DIR = LAW_ROOT / "CONTRACTS" / "_runs"
LOGS_DIR = RUNS_DIR / "mcp_logs"

SERVER_NAME = "ags-mcp-server"
SERVER_VERSION = "0.3.0"
MCP_VERSION = "2024-11-05"
SUPPORTED_MCP_VERSIONS = ("2024-11-05", "2025-03-26")

ALLOWED_CONTEXT_TYPES = ("decisions", "preferences", "rejected", "open")
DEFAULT_SKILL_TIMEOUT_SECONDS = 60
MAX_SKILL_TIMEOUT_SECONDS = 300
BOARD_TOOLS = {
    "board_checkpoint": "checkpoint",
    "board_discover": "discover",
    "board_evidence": "evidence",
    "board_tasks": "tasks",
}


def load_schema(name: str) -> Dict[str, Any]:
    """Load a JSON schema from CAPABILITY/MCP/schemas/."""
    schema_path = SCHEMAS_DIR / f"{name}.json"
    if schema_path.exists():
        return json.loads(schema_path.read_text(encoding="utf-8"))
    return {}


def _parse_frontmatter(text: str) -> Dict[str, Any]:
    """Lightweight stdlib YAML-frontmatter parser for markdown governance docs."""
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end == -1:
        return {}
    block = text[3:end]
    meta: Dict[str, Any] = {}
    current_list_key: Optional[str] = None
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- ") and current_list_key:
            meta.setdefault(current_list_key, []).append(line[2:].strip().strip("'\""))
            continue
        if ":" in line:
            key, _, val = line.partition(":")
            key = key.strip()
            val = val.strip()
            if val.startswith("[") and val.endswith("]"):
                items = [
                    item.strip().strip("'\"")
                    for item in val[1:-1].split(",")
                    if item.strip()
                ]
                meta[key] = items
                current_list_key = None
            elif val == "":
                meta[key] = []
                current_list_key = key
            else:
                meta[key] = val.strip("'\"")
                current_list_key = None
    return meta


def _extract_title(text: str, fallback: str) -> str:
    meta = _parse_frontmatter(text)
    if isinstance(meta.get("title"), str) and meta["title"]:
        return meta["title"]
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def _split_markdown_sections(text: str, fallback_title: str) -> List[Dict[str, Any]]:
    """Split markdown text into heading-aware sections with 1-based line ranges."""
    lines = text.splitlines()
    sections: List[Dict[str, Any]] = []
    current_heading = fallback_title
    start_line = 1
    buf: List[str] = []

    for lineno, line in enumerate(lines, start=1):
        if line.startswith("#"):
            if buf:
                body = "\n".join(buf)
                sections.append({
                    "heading": current_heading,
                    "start_line": start_line,
                    "end_line": lineno - 1,
                    "text": body,
                    "text_lower": body.lower(),
                })
            current_heading = line.lstrip("#").strip() or fallback_title
            start_line = lineno
            buf = [line]
        else:
            buf.append(line)

    if buf:
        body = "\n".join(buf)
        sections.append({
            "heading": current_heading,
            "start_line": start_line,
            "end_line": max(start_line, len(lines)),
            "text": body,
            "text_lower": body.lower(),
        })
    return sections


def governed_tool(func: Callable) -> Callable:
    """Enforce quarantine + lightweight in-process governance gate before mutating tools."""

    @functools.wraps(func)
    def wrapper(self: "AGSMCPServer", args: Dict[str, Any]) -> Dict[str, Any]:
        quarantine_file = PROJECT_ROOT / ".quarantine"
        if quarantine_file.exists():
            return {
                "content": [{
                    "type": "text",
                    "text": "GOVERNANCE BLOCK: System is in quarantine mode (.quarantine exists).",
                }],
                "isError": True,
            }
        return func(self, args)

    return wrapper


class AGSMCPServer:
    """MCP server implementation for the Agent Governance System."""

    def __init__(self) -> None:
        self.tools_schema = load_schema("tools")
        self.resources_schema = load_schema("resources")
        self.tool_handlers = self._build_tool_registry()
        self._tool_validators: Dict[str, Draft7Validator] = {
            name: Draft7Validator(tool_def["inputSchema"])
            for name, tool_def in self.tools_schema.get("definitions", {}).items()
            if isinstance(tool_def, dict) and "inputSchema" in tool_def
        }
        self._doc_cache: Dict[Path, tuple[int, str, List[Dict[str, Any]]]] = {}
        self._initialized = False
        self.session_id = str(uuid.uuid4())
        self.connected_at = datetime.now(timezone.utc).isoformat()
        self.writer = GuardedWriter(
            project_root=PROJECT_ROOT,
            tmp_roots=[
                "LAW/CONTRACTS/_runs/_tmp",
                "CAPABILITY/PRIMITIVES/_scratch",
                "NAVIGATION/CORTEX/_generated/_tmp",
            ],
            durable_roots=[
                "LAW/CONTRACTS/_runs",
                "NAVIGATION/CORTEX/_generated",
            ],
            exclusions=[
                "LAW/CANON",
                "AGENTS.md",
                "BUILD",
                ".git",
            ],
        )
        self.writer.open_commit_gate()

    # =========================================================================
    # JSON-RPC 2.0 DISPATCH
    # =========================================================================

    def handle_request(self, request: Any) -> Optional[Dict[str, Any]]:
        """Handle an incoming JSON-RPC 2.0 request."""
        if not isinstance(request, dict):
            return self._error_response(None, -32600, "Invalid Request: expected JSON object")

        method = request.get("method", "")
        params = request.get("params") or {}
        if not isinstance(params, dict):
            return self._error_response(request.get("id"), -32602, "Invalid params: expected object")

        is_notification = "id" not in request
        request_id = request.get("id")

        if method == "notifications/initialized":
            self._handle_initialized(params)
            return None

        try:
            if method == "initialize":
                result = self._handle_initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = self._handle_tools_list(params)
            elif method == "tools/call":
                if request_id is None and params.get("name") in BOARD_TOOLS:
                    # A notification cannot receive a receipt or a reservation number.
                    return None
                result = self._handle_tools_call(params)
            elif method == "resources/list":
                result = self._handle_resources_list(params)
            elif method == "resources/templates/list":
                result = {"resourceTemplates": []}
            elif method == "resources/read":
                result = self._handle_resources_read(params)
            elif method == "prompts/list":
                result = self._handle_prompts_list(params)
            elif method == "prompts/get":
                result = self._handle_prompts_get(params)
            else:
                if is_notification:
                    return None
                return self._error_response(request_id, -32601, f"Method not found: {method}")

            if is_notification:
                return None
            return self._success_response(request_id, result)
        except KeyError as exc:
            if is_notification:
                return None
            return self._error_response(request_id, -32002, str(exc).strip("'\""))
        except ValueError as exc:
            if is_notification:
                return None
            return self._error_response(request_id, -32602, str(exc))
        except Exception as exc:
            if is_notification:
                return None
            return self._error_response(request_id, -32603, f"Internal error: {exc}")

    def _success_response(self, request_id: Any, result: Any) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _error_response(self, request_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}

    # =========================================================================
    # ADR-021 AUDIT LOGGING
    # =========================================================================

    def _rotate_audit_log(self, log_file: Path) -> None:
        """Rotate audit.jsonl if it exceeds 5 MB (keeps 5 backups)."""
        max_bytes = 5 * 1024 * 1024
        max_backups = 5
        try:
            if not log_file.exists() or log_file.stat().st_size < max_bytes:
                return
            for i in range(max_backups - 1, 0, -1):
                src = log_file.parent / f"{log_file.name}.{i}"
                dst = log_file.parent / f"{log_file.name}.{i + 1}"
                if src.exists():
                    self.writer.replace_durable(src, dst)
            self.writer.replace_durable(log_file, log_file.parent / f"{log_file.name}.1")
        except Exception as exc:
            print(f"[WARNING] Audit log rotation failed: {exc}", file=sys.stderr)

    def _audit_log(
        self,
        tool: str,
        args: Dict[str, Any],
        result_type: str,
        result_data: Any = None,
        duration: float = 0.0,
    ) -> None:
        """Append a JSON record with ADR-021 session_id to LOGS_DIR/audit.jsonl."""
        try:
            self.writer.mkdir_durable(LOGS_DIR, parents=True, exist_ok=True)
            log_file = LOGS_DIR / "audit.jsonl"
            self._rotate_audit_log(log_file)

            safe_args = dict(args)
            if "content" in safe_args and len(str(safe_args["content"])) > 200:
                safe_args["content"] = str(safe_args["content"])[:200] + "...(truncated)"

            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "session_id": self.session_id,
                "tool": tool,
                "arguments": safe_args,
                "status": result_type,
                "duration_ms": round(duration * 1000, 2),
                "result_summary": str(result_data)[:200] if result_data else None,
            }
            line = json.dumps(entry, separators=(",", ":")) + "\n"
            with open(log_file, "a", encoding="utf-8") as handle:
                if os.name != "nt":
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                    try:
                        handle.write(line)
                        handle.flush()
                    finally:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                else:
                    handle.write(line)
                    handle.flush()
        except Exception as exc:
            print(f"[WARNING] Audit log failure: {exc}", file=sys.stderr)

    def _tail_session_audit(self, log_file: Path, limit: int) -> List[Dict[str, Any]]:
        """Read matching session_id audit entries from the tail of audit.jsonl."""
        if not log_file.exists():
            return []
        entries: List[Dict[str, Any]] = []
        # Read at most the last 512 KiB to avoid loading multi-MB logs into memory.
        max_read = 512 * 1024
        size = log_file.stat().st_size
        with open(log_file, "rb") as handle:
            if size > max_read:
                handle.seek(size - max_read)
                handle.readline()  # discard partial leading line
            raw_lines = handle.read().decode("utf-8", errors="replace").splitlines()
        for raw in reversed(raw_lines):
            if not raw.strip():
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if entry.get("session_id") == self.session_id:
                entries.append(entry)
                if len(entries) >= limit:
                    break
        return entries

    # =========================================================================
    # PATH & RECORD HELPERS
    # =========================================================================

    def _context_records(self, record_type: str) -> List[Dict[str, Any]]:
        """List markdown records under an allowlisted LAW/CONTEXT/<type> directory."""
        if record_type not in ALLOWED_CONTEXT_TYPES:
            raise ValueError(
                f"Invalid context type {record_type!r}. Allowed: {', '.join(ALLOWED_CONTEXT_TYPES)}"
            )
        context_root = (LAW_ROOT / "CONTEXT").resolve()
        context_dir = (context_root / record_type).resolve()
        if not is_path_under_root(context_dir, context_root) or not context_dir.exists():
            return []

        records: List[Dict[str, Any]] = []
        for md_file in sorted(context_dir.glob("*.md")):
            text = md_file.read_text(encoding="utf-8", errors="ignore")
            meta = _parse_frontmatter(text)
            records.append({
                "id": str(meta.get("id") or md_file.stem),
                "path": md_file.relative_to(PROJECT_ROOT).as_posix(),
                "title": _extract_title(text, md_file.stem),
                "status": str(meta.get("status", "")),
                "tags": meta.get("tags", []) if isinstance(meta.get("tags"), list) else [],
                "_content": text,
            })
        return records

    def _resolve_canon_file(self, file_name: str) -> Optional[Path]:
        """Resolve a canon stem via canon.json first, then subdir fallback (strictly under LAW/CANON)."""
        canon_root = (LAW_ROOT / "CANON").resolve()
        target_upper = file_name.upper()
        canon_index_path = canon_root / "canon.json"
        if canon_index_path.exists():
            try:
                canon_index = json.loads(canon_index_path.read_text(encoding="utf-8"))
                for bucket in canon_index.get("buckets", {}).values():
                    for rel_path in bucket.get("files", []):
                        candidate = (canon_root / rel_path).resolve()
                        if (
                            candidate.stem.upper() == target_upper
                            and candidate.exists()
                            and is_path_under_root(candidate, canon_root)
                        ):
                            return candidate
            except Exception as exc:
                print(f"[WARNING] Failed to read canon.json: {exc}", file=sys.stderr)

        direct = (canon_root / f"{file_name}.md").resolve()
        if direct.exists() and is_path_under_root(direct, canon_root):
            return direct

        for candidate in sorted(canon_root.glob("*/*.md")):
            if candidate.parent.name == "archive":
                continue
            resolved = candidate.resolve()
            if resolved.stem.upper() == target_upper and is_path_under_root(resolved, canon_root):
                return resolved
        return None

    def _iter_skill_dirs(self) -> List[Path]:
        """Return all live skill directories (top-level and categorized, excluding _TEMPLATE/_*)."""
        skills: List[Path] = []
        if not SKILLS_DIR.exists():
            return skills
        for entry in sorted(SKILLS_DIR.iterdir()):
            if not entry.is_dir() or entry.name.startswith("_"):
                continue
            if (entry / "SKILL.md").exists():
                skills.append(entry)
                continue
            for child in sorted(entry.iterdir()):
                if child.is_dir() and not child.name.startswith("_") and (child / "SKILL.md").exists():
                    skills.append(child)
        return skills

    def _find_skill_dir(self, skill_name: str) -> Optional[Path]:
        """Resolve skill by either bare name or category/name; never resolves _TEMPLATE or _*."""
        cleaned = skill_name.strip().replace("\\", "/").strip("/")
        if not cleaned or ".." in cleaned.split("/"):
            return None
        for part in cleaned.split("/"):
            if part.startswith("_"):
                return None

        for skill_dir in self._iter_skill_dirs():
            rel = skill_dir.relative_to(SKILLS_DIR).as_posix()
            if rel == cleaned or skill_dir.name == cleaned:
                return skill_dir
        return None

    # =========================================================================
    # MCP PROTOCOL HANDLERS
    # =========================================================================

    def _handle_initialize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        self._initialized = True
        requested = params.get("protocolVersion")
        negotiated = requested if requested in SUPPORTED_MCP_VERSIONS else MCP_VERSION
        return {
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
                "prompts": {"listChanged": False},
            },
            "serverInfo": {
                "name": SERVER_NAME,
                "version": SERVER_VERSION,
            },
        }

    def _handle_initialized(self, params: Dict[str, Any]) -> None:
        self._initialized = True

    def _handle_tools_list(self, params: Dict[str, Any]) -> Dict[str, Any]:
        tools = []
        for tool_def in self.tools_schema.get("definitions", {}).values():
            entry: Dict[str, Any] = {
                "name": tool_def["name"],
                "description": tool_def["description"],
                "inputSchema": tool_def["inputSchema"],
            }
            if "annotations" in tool_def:
                entry["annotations"] = tool_def["annotations"]
            tools.append(entry)
        return {"tools": tools}

    def _build_tool_registry(self) -> Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]:
        return {
            "canon_read": self._tool_canon_read,
            "context_search": self._tool_context_search,
            "context_review": self._tool_context_review,
            "cortex_query": self._tool_cortex_query,
            "governance_check": self._tool_governance_check,
            "skill_discovery": self._tool_skill_discovery,
            "skill_run": self._tool_skill_run,
            "session_info": self._tool_session_info,
            **{name: functools.partial(self._tool_board, name) for name in BOARD_TOOLS},
        }

    def _handle_tools_call(self, params: Dict[str, Any]) -> Dict[str, Any]:
        tool_name = params.get("name", "")
        arguments = params.get("arguments", {})
        if tool_name not in BOARD_TOOLS:
            arguments = arguments or {}
        if not isinstance(arguments, dict):
            return {
                "content": [{"type": "text", "text": "Tool arguments must be a JSON object"}],
                "isError": True,
            }

        start_time = time.perf_counter()
        handler = self.tool_handlers.get(tool_name)
        if handler is None:
            result: Dict[str, Any] = {
                "content": [{"type": "text", "text": f"Unknown tool: {tool_name}"}],
                "isError": True,
            }
            status = "error"
        else:
            validator = self._tool_validators.get(tool_name)
            schema_errors = list(validator.iter_errors(arguments)) if validator else []
            if schema_errors:
                first = schema_errors[0]
                loc = ".".join(str(p) for p in first.path) or "(root)"
                result = {
                    "content": [{
                        "type": "text",
                        "text": f"Invalid arguments for '{tool_name}' at {loc}: {first.message}",
                    }],
                    "isError": True,
                }
                status = "error"
            else:
                try:
                    result = handler(arguments)
                    status = "error" if result.get("isError") else "success"
                except Exception as exc:
                    result = {
                        "content": [{"type": "text", "text": f"Tool error ({tool_name}): {exc}"}],
                        "isError": True,
                    }
                    status = "error"

        duration = time.perf_counter() - start_time
        result_text = result.get("content", [{}])[0].get("text", "") if result.get("content") else ""
        if tool_name in BOARD_TOOLS:
            # Local drafts, reader state, receipt digests and query text stay out
            # of the shared audit tail, including errors from schema validation.
            self._audit_log(tool_name, {}, status, None, duration)
        else:
            self._audit_log(tool_name, arguments, status, result_text, duration)
        return result

    def _handle_resources_list(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {"resources": self.resources_schema.get("resources", [])}

    def _handle_resources_read(self, params: Dict[str, Any]) -> Dict[str, Any]:
        uri = params.get("uri", "")
        canon_map = {
            "ags://canon/agreement": "AGREEMENT",
            "ags://canon/contract": "CONTRACT",
            "ags://canon/invariants": "INVARIANTS",
            "ags://canon/versioning": "VERSIONING",
            "ags://canon/crisis": "CRISIS",
            "ags://canon/stewardship": "STEWARDSHIP",
            "ags://canon/verification": "VERIFICATION_PROTOCOL_CANON",
        }

        if uri in canon_map:
            path = self._resolve_canon_file(canon_map[uri])
            if not path:
                raise KeyError(f"Resource file not found: {uri}")
            return {
                "contents": [{
                    "uri": uri,
                    "mimeType": "text/markdown",
                    "text": path.read_text(encoding="utf-8", errors="ignore"),
                }]
            }

        static_map = {
            "ags://maps/entrypoints": NAVIGATION_ROOT / "maps" / "ENTRYPOINTS.md",
            "ags://agents": PROJECT_ROOT / "AGENTS.md",
        }
        if uri in static_map:
            path = static_map[uri]
            if not path.exists():
                raise KeyError(f"Resource file not found: {uri}")
            return {
                "contents": [{
                    "uri": uri,
                    "mimeType": "text/markdown",
                    "text": path.read_text(encoding="utf-8", errors="ignore"),
                }]
            }

        if uri.startswith("ags://context/"):
            record_type = uri.split("/")[-1]
            if record_type not in ALLOWED_CONTEXT_TYPES:
                raise KeyError(f"Unknown resource URI: {uri}")
            records = [
                {k: v for k, v in rec.items() if k != "_content"}
                for rec in self._context_records(record_type)
            ]
            return {
                "contents": [{
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(records, indent=2),
                }]
            }

        raise KeyError(f"Unknown resource URI: {uri}")

    def _handle_prompts_list(self, params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "prompts": [
                {
                    "name": "genesis",
                    "description": "Bootstrap prompt for agent session initialization",
                    "arguments": [],
                },
                {
                    "name": "skill_template",
                    "description": "Template files (SKILL.md, run.py, validate.py) for creating a new skill per ADR-017",
                    "arguments": [{"name": "skill_name", "description": "Name of the new skill", "required": True}],
                },
                {
                    "name": "conflict_resolution",
                    "description": "Arbitration process for rule/instruction conflicts",
                    "arguments": [],
                },
                {
                    "name": "deprecation_workflow",
                    "description": "Process for deprecating and archiving canon rules (INV-010)",
                    "arguments": [],
                },
            ]
        }

    def _handle_prompts_get(self, params: Dict[str, Any]) -> Dict[str, Any]:
        name = params.get("name", "")
        arguments = params.get("arguments") or {}

        if name == "genesis":
            path = PROJECT_ROOT / "AGENTS.md"
            if not path.exists():
                raise ValueError("AGENTS.md not found at repository root")
            return {
                "description": "Agent Bootstrap Contract (AGENTS.md)",
                "messages": [{"role": "user", "content": {"type": "text", "text": path.read_text(encoding="utf-8")}}],
            }

        if name == "skill_template":
            skill_name = str(arguments.get("skill_name", "my-skill"))
            template_dir = SKILLS_DIR / "_TEMPLATE"
            parts: List[str] = [f"# Create Skill: {skill_name}\n"]
            for fname, lang in (("SKILL.md", "markdown"), ("run.py", "python"), ("validate.py", "python")):
                fpath = template_dir / fname
                if fpath.exists():
                    parts.append(f"## {fname}\n```{lang}\n{fpath.read_text(encoding='utf-8')}\n```\n")
            return {
                "description": f"Skill template for {skill_name}",
                "messages": [{"role": "user", "content": {"type": "text", "text": "\n".join(parts)}}],
            }

        if name == "conflict_resolution":
            path = self._resolve_canon_file("CONTRACT")
            if not path:
                raise ValueError("CONTRACT.md not found in LAW/CANON/")
            return {
                "description": "Authority Gradient & Conflict Arbitration (CONTRACT.md)",
                "messages": [{"role": "user", "content": {"type": "text", "text": path.read_text(encoding="utf-8")}}],
            }

        if name == "deprecation_workflow":
            path = self._resolve_canon_file("VERSIONING")
            if not path:
                raise ValueError("VERSIONING.md not found in LAW/CANON/")
            return {
                "description": "Versioning, Deprecation & Migration Policy (VERSIONING.md)",
                "messages": [{"role": "user", "content": {"type": "text", "text": path.read_text(encoding="utf-8")}}],
            }

        raise ValueError(f"Unknown prompt: {name!r}")

    # =========================================================================
    # TOOL IMPLEMENTATIONS
    # =========================================================================

    def _tool_canon_read(self, args: Dict[str, Any]) -> Dict[str, Any]:
        raw_name = str(args.get("file", ""))
        file_name = raw_name.upper()
        if not re.fullmatch(r"[A-Z0-9_-]+", file_name):
            return {
                "content": [{"type": "text", "text": f"Invalid canon file name: {raw_name!r}"}],
                "isError": True,
            }
        canon_path = self._resolve_canon_file(file_name)
        if not canon_path:
            return {
                "content": [{"type": "text", "text": f"Canon file not found: {file_name}"}],
                "isError": True,
            }
        return {"content": [{"type": "text", "text": canon_path.read_text(encoding="utf-8", errors="ignore")}]}

    def _tool_context_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        record_type = str(args.get("type", "decisions"))
        if record_type not in ALLOWED_CONTEXT_TYPES:
            return {
                "content": [{
                    "type": "text",
                    "text": f"Invalid context type {record_type!r}. Allowed: {', '.join(ALLOWED_CONTEXT_TYPES)}",
                }],
                "isError": True,
            }

        query = str(args.get("query", "")).lower().strip()
        status_filter = str(args.get("status", "")).lower().strip()
        raw_tags = args.get("tags") or []
        tags_filter = [str(t).lower() for t in raw_tags] if isinstance(raw_tags, list) else []
        limit = clamp_limit(args.get("limit"), default=50)

        results: List[Dict[str, Any]] = []
        for rec in self._context_records(record_type):
            content_lower = rec["_content"].lower()
            if query and query not in content_lower and query not in rec["id"].lower():
                continue
            if status_filter and rec["status"].lower() != status_filter:
                continue
            if tags_filter:
                rec_tags_lower = {t.lower() for t in rec["tags"]}
                if not any(tag in rec_tags_lower or tag in content_lower for tag in tags_filter):
                    continue
            results.append({
                "id": rec["id"],
                "path": rec["path"],
                "title": rec["title"],
                "status": rec["status"],
                "tags": rec["tags"],
            })
            if len(results) >= limit:
                break

        return {"content": [{"type": "text", "text": json.dumps(results, indent=2)}]}

    def _tool_context_review(self, args: Dict[str, Any]) -> Dict[str, Any]:
        from CAPABILITY.TOOLS.utilities.review_context import check_reviews

        days = clamp_limit(args.get("days"), default=30, minimum=0, maximum=3650)
        reviews = check_reviews(days)

        today = datetime.now(timezone.utc).date()

        def _serialize(record: Any) -> Dict[str, Any]:
            review_dt = getattr(record, "review", None)
            days_until = (review_dt.date() - today).days if review_dt else None
            rel_path = (
                record.path.relative_to(PROJECT_ROOT).as_posix()
                if is_path_under_root(record.path.resolve(), PROJECT_ROOT.resolve())
                else str(record.path)
            )
            return {
                "id": record.id,
                "title": getattr(record, "title", record.id),
                "path": rel_path,
                "status": record.status,
                "review_date": review_dt.strftime("%Y-%m-%d") if review_dt else None,
                "days_until": days_until,
                "confidence": record.confidence,
            }

        payload = {
            "checked_days": days,
            "overdue": [_serialize(r) for r in reviews["overdue"]],
            "upcoming": [_serialize(r) for r in reviews["upcoming"]],
            "no_review": [_serialize(r) for r in reviews["no_review"]],
            "healthy_count": len(reviews["healthy"]),
        }
        return {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}

    def _load_cached_doc(self, md_path: Path) -> tuple[str, List[Dict[str, Any]]]:
        """Return (title, sections) for a markdown file, cached by mtime_ns."""
        mtime_ns = md_path.stat().st_mtime_ns
        cached = self._doc_cache.get(md_path)
        if cached is not None and cached[0] == mtime_ns:
            return cached[1], cached[2]
        text = md_path.read_text(encoding="utf-8", errors="ignore")
        title = _extract_title(text, md_path.stem)
        sections = _split_markdown_sections(text, title)
        self._doc_cache[md_path] = (mtime_ns, title, sections)
        return title, sections

    def _tool_cortex_query(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Heading-aware, mtime-cached stdlib search across canon, context, maps, inbox, and AGENTS.md."""
        query = str(args.get("query", "")).strip()
        if not query:
            return {"content": [{"type": "text", "text": "Error: 'query' parameter is required"}], "isError": True}

        scope = str(args.get("scope", "all")).lower().strip()
        allowed_scopes = {"all", "canon", "context", "maps", "inbox"}
        if scope not in allowed_scopes:
            return {
                "content": [{"type": "text", "text": f"Invalid scope {scope!r}. Allowed: {', '.join(sorted(allowed_scopes))}"}],
                "isError": True,
            }
        limit = clamp_limit(args.get("limit"), default=10)

        candidates: List[Path] = []
        if scope in ("all", "canon") and (LAW_ROOT / "CANON").exists():
            candidates.extend(sorted((LAW_ROOT / "CANON").rglob("*.md")))
        if scope in ("all", "context") and (LAW_ROOT / "CONTEXT").exists():
            candidates.extend(sorted((LAW_ROOT / "CONTEXT").rglob("*.md")))
        if scope in ("all", "maps") and (NAVIGATION_ROOT / "maps").exists():
            candidates.extend(sorted((NAVIGATION_ROOT / "maps").rglob("*.md")))
        if scope in ("all", "inbox") and (PROJECT_ROOT / "INBOX").exists():
            candidates.extend(sorted((PROJECT_ROOT / "INBOX").glob("*.md")))
        if scope == "all" and (PROJECT_ROOT / "AGENTS.md").exists():
            candidates.append(PROJECT_ROOT / "AGENTS.md")

        query_lower = query.lower()
        tokens = [t for t in re.findall(r"[a-z0-9_-]+", query_lower) if len(t) >= 2]
        if not tokens:
            tokens = [query_lower]

        scored: List[tuple[int, str, str, str, int, int, str]] = []
        for md_path in candidates:
            rel = md_path.relative_to(PROJECT_ROOT).as_posix()
            rel_lower = rel.lower()
            title, sections = self._load_cached_doc(md_path)

            file_boost = 0
            if query_lower in rel_lower:
                file_boost += 10
            for tok in tokens:
                if tok in rel_lower:
                    file_boost += 4

            best_sec: Optional[Dict[str, Any]] = None
            best_score = 0
            for sec in sections:
                sec_lower = sec["text_lower"]
                heading_lower = sec["heading"].lower()
                sec_score = file_boost
                if query_lower in heading_lower:
                    sec_score += 8
                if query_lower in sec_lower:
                    sec_score += 6
                matched_tokens = 0
                for tok in tokens:
                    hits = sec_lower.count(tok)
                    if tok in heading_lower:
                        sec_score += 3
                    if hits:
                        matched_tokens += 1
                        sec_score += min(hits, 5)
                if sec_score == file_boost and file_boost == 0:
                    continue
                if len(tokens) > 1 and matched_tokens == 0 and file_boost == 0:
                    continue
                if sec_score > best_score:
                    best_score = sec_score
                    best_sec = sec

            if best_sec is None or best_score == 0:
                continue

            sec_text = best_sec["text"]
            sec_lower = best_sec["text_lower"]
            idx = sec_lower.find(query_lower)
            if idx == -1:
                for tok in tokens:
                    idx = sec_lower.find(tok)
                    if idx != -1:
                        break
            if idx == -1:
                idx = 0
            start = max(0, idx - 80)
            end = min(len(sec_text), idx + 180)
            snippet = " ".join(sec_text[start:end].split())
            scored.append((
                best_score,
                rel,
                title,
                best_sec["heading"],
                int(best_sec["start_line"]),
                int(best_sec["end_line"]),
                snippet,
            ))

        scored.sort(key=lambda item: (-item[0], item[1]))
        payload = {
            "query": query,
            "scope": scope,
            "total_matches": len(scored),
            "results": [
                {
                    "path": rel,
                    "title": title,
                    "section": heading,
                    "start_line": start_line,
                    "end_line": end_line,
                    "score": score,
                    "snippet": snippet,
                }
                for score, rel, title, heading, start_line, end_line, snippet in scored[:limit]
            ],
        }
        return {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}

    def _tool_governance_check(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Single-call preflight: branch, dirty files, Lab boundary route, critic, and canon check."""
        from CAPABILITY.TOOLS.governance import critic
        from CAPABILITY.TOOLS.utilities import lab_scope

        include_canon_js = bool(args.get("include_canon_js", True))

        branch_proc = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        branch = branch_proc.stdout.strip() or "(detached)"

        status_proc = subprocess.run(
            ["git", "status", "--porcelain=v1"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        dirty_files: List[str] = []
        for raw_line in status_proc.stdout.splitlines():
            if not raw_line.strip():
                continue
            body = raw_line[3:].strip().strip('"').replace("\\", "/")
            if " -> " in body:
                src, dst = body.rsplit(" -> ", 1)
                dirty_files.extend([src.strip().strip('"'), dst.strip().strip('"')])
            else:
                dirty_files.append(body)

        scope_error: Optional[str] = None
        if not dirty_files:
            route = "CLEAN"
        else:
            try:
                scope_res = lab_scope.classify_paths(dirty_files)
                route = scope_res.route.value if scope_res.route else "CLEAN"
            except lab_scope.ScopeViolation as exc:
                route = "MIXED_REJECT"
                scope_error = str(exc)

        quarantined = (PROJECT_ROOT / ".quarantine").exists()
        critic_violations: List[str] = []
        critic_violations.extend(critic.check_skill_fixtures())
        critic_violations.extend(critic.check_raw_fs_access())
        critic_violations.extend(critic.check_skill_manifests())
        critic_violations.extend(critic.check_schema_validation())
        critic_violations.extend(critic.check_adr_uniqueness())
        critic_violations.extend(critic.check_prompt_canon_hashes())
        critic_violations.extend(critic.check_terminal_spawning())
        critic_violations.extend(critic.check_log_output_roots())
        critic_violations.extend(critic.check_context_edits(dirty_files))
        critic_violations.extend(critic.check_output_roots(dirty_files))
        critic_violations.extend(critic.check_cat_cas_manifesto(dirty_files))
        critic_violations.extend(critic.check_testbench_hygiene())

        canon_js: Dict[str, Any] = {"checked": False, "ok": True, "summary": "skipped"}
        if include_canon_js:
            cg = critic.check_canon_governance(dirty_files)
            summary_parts = list(cg["errors"]) + list(cg["warnings"])
            canon_js = {
                "checked": True,
                "ok": bool(cg["ok"]),
                "summary": "; ".join(summary_parts) if summary_parts else "GOVERNANCE CHECK PASSED",
            }

        overall_ok = (
            not quarantined
            and route != "MIXED_REJECT"
            and len(critic_violations) == 0
            and bool(canon_js["ok"])
        )
        payload = {
            "ok": overall_ok,
            "branch": branch,
            "quarantined": quarantined,
            "route": route,
            "scope_error": scope_error,
            "dirty_files": dirty_files[:100],
            "dirty_count": len(dirty_files),
            "critic_violations": critic_violations,
            "canon_governance": canon_js,
        }
        return {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}

    def _tool_skill_discovery(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Live stdlib skill discovery over CAPABILITY/SKILLS/**/SKILL.md (zero DB/ML deps)."""
        query = str(args.get("query", "")).strip()
        limit = clamp_limit(args.get("limit"), default=10)
        tokens = [t for t in re.findall(r"[a-z0-9_-]+", query.lower()) if len(t) >= 2]

        matches: List[tuple[int, Dict[str, Any]]] = []
        for skill_dir in self._iter_skill_dirs():
            rel = skill_dir.relative_to(SKILLS_DIR).as_posix()
            skill_md = (skill_dir / "SKILL.md").read_text(encoding="utf-8", errors="ignore")
            meta = _parse_frontmatter(skill_md)
            name = str(meta.get("name") or skill_dir.name)
            description = str(meta.get("description") or _extract_title(skill_md, name))
            status = str(meta.get("status") or "active")

            if not query:
                score = 1
            else:
                haystack = f"{rel} {name} {description} {skill_md[:1500]}".lower()
                score = 0
                if query.lower() in f"{rel} {name}".lower():
                    score += 10
                if query.lower() in haystack:
                    score += 5
                for tok in tokens:
                    if tok in name.lower() or tok in rel.lower():
                        score += 4
                    if tok in haystack:
                        score += 1
                if score == 0:
                    continue

            matches.append((
                score,
                {
                    "skill": rel,
                    "name": name,
                    "description": description,
                    "status": status,
                    "has_runner": (skill_dir / "run.py").exists(),
                    "score": score,
                },
            ))

        matches.sort(key=lambda item: (-item[0], item[1]["skill"]))
        payload = {
            "query": query,
            "total_skills": len(self._iter_skill_dirs()),
            "matches": [item[1] for item in matches[:limit]],
        }
        return {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}

    @governed_tool
    def _tool_skill_run(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a live skill under CAPABILITY/SKILLS with governed temp I/O and bounded timeout."""
        skill_name = str(args.get("skill", "")).strip()
        skill_input = args.get("input", {})
        if not skill_name:
            return {"content": [{"type": "text", "text": "Error: 'skill' parameter is required"}], "isError": True}

        skill_dir = self._find_skill_dir(skill_name)
        if not skill_dir:
            available = ", ".join(d.relative_to(SKILLS_DIR).as_posix() for d in self._iter_skill_dirs())
            return {
                "content": [{"type": "text", "text": f"Skill not found: {skill_name!r}. Available: {available}"}],
                "isError": True,
            }

        run_script = skill_dir / "run.py"
        if not run_script.exists():
            return {
                "content": [{"type": "text", "text": f"Skill '{skill_name}' has no run.py implementation"}],
                "isError": True,
            }

        timeout = clamp_limit(
            args.get("timeout"),
            default=DEFAULT_SKILL_TIMEOUT_SECONDS,
            minimum=1,
            maximum=MAX_SKILL_TIMEOUT_SECONDS,
        )

        tmp_dir = RUNS_DIR / "_tmp" / "mcp_skill_run" / uuid.uuid4().hex[:12]
        input_path = tmp_dir / "input.json"
        output_path = tmp_dir / "output.json"

        try:
            self.writer.mkdir_tmp(tmp_dir, parents=True, exist_ok=True)
            self.writer.write_tmp(input_path, json.dumps(skill_input, indent=2))
            proc = subprocess.run(
                [sys.executable, str(run_script), str(input_path), str(output_path)],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode != 0:
                return {
                    "content": [{
                        "type": "text",
                        "text": f"Skill execution failed (exit {proc.returncode}):\n{proc.stderr or proc.stdout}",
                    }],
                    "isError": True,
                }
            output_text = (
                output_path.read_text(encoding="utf-8", errors="ignore")
                if output_path.exists()
                else (proc.stdout or "{}")
            )
            return {"content": [{"type": "text", "text": output_text}]}
        except subprocess.TimeoutExpired:
            return {
                "content": [{"type": "text", "text": f"Skill '{skill_name}' timed out after {timeout}s"}],
                "isError": True,
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def _tool_board(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if ((name == "board_checkpoint" and "ack" in args)
                or (name == "board_tasks" and args.get("action", "list") != "list")):
            return self._board_change({"tool": name, "arguments": args})
        return self._board_result(name, args)

    @governed_tool
    def _board_change(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self._board_result(args["tool"], args["arguments"])

    @staticmethod
    def _board_result(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        # ARCH-001 keeps Lab code out of the governed server process. Both the
        # entrypoint and working directory are fixed, never supplied by a card.
        lab = PROJECT_ROOT / "THOUGHT" / "LAB"
        worker = lab / "_refactor" / "board_worker.py"
        marker = lab / ".agent-root"
        if (worker.resolve() != worker or not worker.is_file() or marker.is_symlink()
                or not marker.is_file() or marker.read_bytes().strip() != b"ags-lab-root-v1"):
            raise ValueError("Lab board worker or isolation marker unavailable")
        request = {"operation": BOARD_TOOLS[name], "arguments": args}
        proc = subprocess.run(
            [sys.executable, "-IB", str(worker)], cwd=lab, input=json.dumps(request).encode(),
            capture_output=True, timeout=MAX_SKILL_TIMEOUT_SECONDS,
        )
        if proc.returncode:
            raise ValueError("Lab board worker failed. Check the local board CLI.")
        response = json.loads(proc.stdout)
        if isinstance(response, dict) and set(response) == {"error"} and isinstance(response["error"], str):
            raise ValueError(response["error"])
        if not isinstance(response, dict) or set(response) != {"result"} or not isinstance(response["result"], dict):
            raise ValueError("Invalid Lab board response")
        result = response["result"]
        text = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return {"content": [{"type": "text", "text": text}]}

    def _tool_session_info(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Return ADR-021 session identity and optional tail of session audit log."""
        identity = dict(resident_identity.current(), session_id=self.session_id)
        if args.get("identity_only"):
            return {"content": [{"type": "text", "text": json.dumps(identity, separators=(",", ":"))}]}
        include_audit_log = bool(args.get("include_audit_log", False))
        limit = clamp_limit(args.get("limit"), default=10)

        info: Dict[str, Any] = {
            **identity,
            "server_name": SERVER_NAME,
            "server_version": SERVER_VERSION,
            "mcp_version": MCP_VERSION,
            "connected_at": self.connected_at,
            "project_root": str(PROJECT_ROOT),
            "audit_log_path": str(LOGS_DIR / "audit.jsonl"),
            "adr_021_compliant": True,
            "tools_count": len(self.tool_handlers),
        }

        if include_audit_log:
            entries = self._tail_session_audit(LOGS_DIR / "audit.jsonl", limit)
            info["audit_log_entries"] = entries
            info["audit_log_count"] = len(entries)

        return {"content": [{"type": "text", "text": json.dumps(info, indent=2)}]}


def run_stdio() -> None:
    """Run MCP server over stdio (supports both Content-Length framing and JSONL)."""
    server = AGSMCPServer()
    mode: Optional[str] = None
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    def _emit(payload: Dict[str, Any]) -> None:
        if mode == "framed":
            _write_framed_json(stdout, payload)
        else:
            _write_jsonl(stdout, payload)

    while True:
        try:
            request, detected_mode = _read_message(stdin, mode)
            if request is None:
                break
            if mode is None and detected_mode is not None:
                mode = detected_mode
            response = server.handle_request(request)
            if response is not None:
                _emit(response)
        except EOFError:
            break
        except json.JSONDecodeError as exc:
            _emit(server._error_response(None, -32700, f"Parse error: {exc}"))
        except ValueError as exc:
            _emit(server._error_response(None, -32600, f"Invalid Request: {exc}"))
        except Exception as exc:
            _emit(server._error_response(None, -32603, f"Internal error: {exc}"))


def main() -> None:
    if "--test" in sys.argv:
        from CAPABILITY.MCP.selftest import run_selftest

        raise SystemExit(run_selftest())
    run_stdio()


if __name__ == "__main__":
    main()
