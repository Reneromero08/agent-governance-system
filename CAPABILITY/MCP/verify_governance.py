#!/usr/bin/env python3
"""Smoke test for MCP server tools, resources, prompts, and schema/doc drift guards.

Exits non-zero on any failure so it acts as a hard CI and local push gate.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jsonschema import Draft7Validator

from CAPABILITY.MCP.primitives import MAX_RESULTS_PER_PAGE, clamp_limit
from CAPABILITY.MCP.server import AGSMCPServer

server = AGSMCPServer()
failures: list[str] = []
MCP_DIR = PROJECT_ROOT / "CAPABILITY" / "MCP"


def _run_tool_test(name: str, args: dict | None = None):
    response = server.handle_request({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": args or {}},
    })
    result = response["result"]
    content = result["content"][0]["text"]
    is_error = result.get("isError", False)
    return content, is_error


def _check(label: str, ok: bool) -> None:
    print(f"{'[OK]' if ok else '[FAIL]'} {label}")
    if not ok:
        failures.append(label)


print("=" * 60)
print("MCP SERVER GOVERNANCE SMOKE TEST")
print("=" * 60)

# --- Core protocol checks ---
ping_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {}})
_check("ping responds with empty result", ping_resp == {"jsonrpc": "2.0", "id": 1, "result": {}})

# --- canon_read ---
content, error = _run_tool_test("canon_read", {"file": "CONTRACT"})
_check("canon_read('CONTRACT') returns content", not error and len(content) > 0)

for evil in ["../CONTEXT/X", "..\\..\\AGENTS", "CANON/../../README"]:
    _, error = _run_tool_test("canon_read", {"file": evil})
    _check(f"canon_read({evil!r}) rejected", error)

# --- context_search (incl. traversal protection) ---
content, error = _run_tool_test("context_search", {"type": "decisions"})
try:
    parsed_decisions = json.loads(content)
    parsed = isinstance(parsed_decisions, list) and len(parsed_decisions) > 0
except (json.JSONDecodeError, TypeError):
    parsed = False
_check("context_search(type='decisions') returns JSON list", not error and parsed)

for evil_type in ["../CANON/CONSTITUTION", "../..", "/etc"]:
    _, error = _run_tool_test("context_search", {"type": evil_type})
    _check(f"context_search(type={evil_type!r}) rejected", error)

# --- cortex_query (heading-aware + inbox scope) ---
content, error = _run_tool_test("cortex_query", {"query": "invariants", "limit": 5})
try:
    cq = json.loads(content)
    first_res = cq.get("results", [{}])[0]
    cq_ok = (
        cq.get("total_matches", 0) > 0
        and isinstance(first_res.get("section"), str)
        and isinstance(first_res.get("start_line"), int)
    )
except (json.JSONDecodeError, TypeError, IndexError):
    cq_ok = False
_check("cortex_query('invariants') returns heading-aware ranked matches", not error and cq_ok)

# --- governance_check ---
content, error = _run_tool_test("governance_check", {"include_canon_js": False})
try:
    gc = json.loads(content)
    gc_ok = "route" in gc and "critic_violations" in gc and "ok" in gc
except (json.JSONDecodeError, TypeError):
    gc_ok = False
_check("governance_check() returns structured preflight verdict", not error and gc_ok)

# --- skill_discovery ---
content, error = _run_tool_test("skill_discovery", {"query": "governance", "limit": 5})
try:
    sd = json.loads(content)
    sd_ok = sd.get("total_skills", 0) > 0 and len(sd.get("matches", [])) > 0
except (json.JSONDecodeError, TypeError):
    sd_ok = False
_check("skill_discovery('governance') returns live skills", not error and sd_ok)

# --- session_info ---
content, error = _run_tool_test("session_info")
try:
    info = json.loads(content)
    has_session = bool(info.get("session_id")) and info.get("adr_021_compliant") is True
except (json.JSONDecodeError, TypeError):
    has_session = False
_check("session_info() returns ADR-021 session_id", not error and has_session)

# --- unknown tool ---
response = server.handle_request({
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {"name": "no_such_tool", "arguments": {}},
})
_check("unknown tool returns error response", response["result"].get("isError", False))

# --- Tool registry & schema meta-validation (schema <-> handlers <-> docs) ---
tools_schema = json.loads((MCP_DIR / "schemas" / "tools.json").read_text(encoding="utf-8"))
Draft7Validator.check_schema(tools_schema)
definitions = tools_schema.get("definitions", {})
for name, tool_def in definitions.items():
    Draft7Validator.check_schema(tool_def["inputSchema"])
    _check(f"tool has MCP annotations: {name}", isinstance(tool_def.get("annotations"), dict))
schema_names = {d.get("name") for d in definitions.values()}
_check(
    "tools.json definitions keys match their name fields",
    all(k == d.get("name") for k, d in definitions.items()),
)
_check("tools.json names == server.tool_handlers keys", schema_names == set(server.tool_handlers.keys()))
readme = (MCP_DIR / "README.md").read_text(encoding="utf-8")
for name in sorted(server.tool_handlers):
    _check(f"README.md documents tool: {name}", f"`{name}`" in readme)

# --- Resources drift ---
resources_schema = json.loads((MCP_DIR / "schemas" / "resources.json").read_text(encoding="utf-8"))
Draft7Validator.check_schema(resources_schema)
for res in resources_schema.get("resources", []):
    uri = res["uri"]
    r_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": uri}})
    _check(f"resource readable: {uri}", bool(r_resp and "result" in r_resp))

# --- Limit clamping ---
_check("clamp_limit caps huge values", clamp_limit(10**9) == MAX_RESULTS_PER_PAGE)
_check("clamp_limit defaults bad input", clamp_limit("junk", default=7) == 7)
_check("clamp_limit floors at 1", clamp_limit(-5) == 1)

# --- canon_read enum drift (schema <-> canon.json) ---
canon_index = json.loads((PROJECT_ROOT / "LAW" / "CANON" / "canon.json").read_text(encoding="utf-8"))
canon_stems = {
    Path(rel).stem.upper()
    for bucket in canon_index.get("buckets", {}).values()
    for rel in bucket.get("files", [])
}
enum_entries = set(definitions["canon_read"]["inputSchema"]["properties"]["file"]["enum"])
_check("canon_read enum == canon.json stems", enum_entries == canon_stems)
for entry in sorted(enum_entries):
    _check(f"canon enum entry resolves: {entry}", server._resolve_canon_file(entry) is not None)

content, error = _run_tool_test("canon_read", {"file": "SPECTRUM-02_RESUME_BUNDLE"})
_check("canon_read accepts hyphenated stem", not error and len(content) > 0)

# --- context_review ---
content, error = _run_tool_test("context_review", {"days": 30})
try:
    review = json.loads(content)
    shape_ok = all(k in review for k in ("checked_days", "overdue", "upcoming"))
except (json.JSONDecodeError, TypeError):
    shape_ok = False
_check("context_review returns expected JSON shape", not error and shape_ok)

print("=" * 60)
if failures:
    print(f"FAILED: {len(failures)} check(s)")
    sys.exit(1)
print("ALL GOVERNANCE CHECKS PASSED")
