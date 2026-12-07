#!/usr/bin/env python3
"""Fail-closed self-test for the AGS MCP server (invoked via `--test`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CAPABILITY.MCP.server import AGSMCPServer


def run_selftest() -> int:
    """Exercise all core MCP server endpoints; returns 0 on pass, 1 on any failure."""
    print("=" * 60)
    print("AGS MCP SERVER SELF-TEST")
    print("=" * 60)

    server = AGSMCPServer()
    failures: list[str] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        status = "OK" if ok else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"[{status}] {label}{suffix}")
        if not ok:
            failures.append(f"{label}{suffix}")

    # 1. Initialize & ping
    init_resp = server.handle_request({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05"},
    })
    check("initialize", bool(init_resp and "result" in init_resp),
          str(init_resp["result"]["serverInfo"]) if init_resp and "result" in init_resp else "missing")

    ping_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}})
    check("ping", ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}})

    # 2. Tools list
    tools_resp = server.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}})
    tool_names = [t["name"] for t in tools_resp["result"]["tools"]] if tools_resp and "result" in tools_resp else []
    check("tools/list", set(tool_names) == set(server.tool_handlers.keys()), f"{len(tool_names)} tools: {tool_names}")

    # 3. Resources list & read
    res_resp = server.handle_request({"jsonrpc": "2.0", "id": 4, "method": "resources/list", "params": {}})
    resources = res_resp["result"]["resources"] if res_resp and "result" in res_resp else []
    check("resources/list", len(resources) > 0, f"{len(resources)} resources")

    read_resp = server.handle_request({
        "jsonrpc": "2.0", "id": 5, "method": "resources/read",
        "params": {"uri": "ags://canon/agreement"},
    })
    check("resources/read(ags://canon/agreement)", bool(read_resp and "result" in read_resp and read_resp["result"]["contents"][0]["text"]))

    # 4. Prompts list & get
    prompts_resp = server.handle_request({"jsonrpc": "2.0", "id": 6, "method": "prompts/list", "params": {}})
    prompts = prompts_resp["result"]["prompts"] if prompts_resp and "result" in prompts_resp else []
    check("prompts/list", len(prompts) >= 4, f"{len(prompts)} prompts")

    prompt_get = server.handle_request({
        "jsonrpc": "2.0", "id": 7, "method": "prompts/get",
        "params": {"name": "genesis", "arguments": {}},
    })
    check("prompts/get(genesis)", bool(prompt_get and "result" in prompt_get and prompt_get["result"]["messages"]))

    # 5. Live tool calls
    tool_checks = [
        ("session_info", {}),
        ("canon_read", {"file": "CONTRACT"}),
        ("context_search", {"type": "decisions"}),
        ("context_review", {"days": 30}),
        ("cortex_query", {"query": "invariants", "limit": 5}),
        ("governance_check", {"include_canon_js": False}),
        ("skill_discovery", {"query": "governance", "limit": 5}),
    ]
    for idx, (tname, targs) in enumerate(tool_checks, start=10):
        resp = server.handle_request({
            "jsonrpc": "2.0", "id": idx, "method": "tools/call",
            "params": {"name": tname, "arguments": targs},
        })
        ok = bool(resp and "result" in resp and not resp["result"].get("isError", False))
        text = resp["result"]["content"][0]["text"] if resp and "result" in resp else ""
        check(f"tool:{tname}", ok and len(text) > 0, f"{len(text)} chars")

    # 6. Security fail-closed checks
    bad_canon = server.handle_request({
        "jsonrpc": "2.0", "id": 90, "method": "tools/call",
        "params": {"name": "canon_read", "arguments": {"file": "../../etc/passwd"}},
    })
    check("security:canon_read traversal blocked", bool(bad_canon and bad_canon["result"].get("isError")))

    bad_ctx = server.handle_request({
        "jsonrpc": "2.0", "id": 91, "method": "tools/call",
        "params": {"name": "context_search", "arguments": {"type": "../CANON/CONSTITUTION"}},
    })
    check("security:context_search traversal blocked", bool(bad_ctx and bad_ctx["result"].get("isError")))

    print("=" * 60)
    if failures:
        print(f"SELF-TEST FAILED: {len(failures)} check(s)")
        return 1
    print("ALL TESTS COMPLETED")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_selftest())
