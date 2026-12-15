"""Comprehensive governance, security, and stdio-protocol tests for CAPABILITY/MCP/."""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from CAPABILITY.MCP import protocol as mcp_protocol
from CAPABILITY.MCP import server as mcp_server
from CAPABILITY.MCP import validation as mcp_validation


@pytest.fixture
def isolated_mcp_server(monkeypatch: pytest.MonkeyPatch):
    """Instantiate AGSMCPServer with isolated durable audit log directory (cleaned on teardown)."""
    run_log_dir = (
        REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / f"mcp_logs_test_{uuid.uuid4().hex[:12]}"
    )
    monkeypatch.setattr(mcp_server, "LOGS_DIR", run_log_dir)

    srv = mcp_server.AGSMCPServer()
    try:
        yield srv, run_log_dir
    finally:
        shutil.rmtree(run_log_dir, ignore_errors=True)


def test_initialize_version_negotiation_ping_and_tools_list(isolated_mcp_server) -> None:
    srv, _ = isolated_mcp_server

    init_resp = srv.handle_request({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-03-26"},
    })
    assert init_resp is not None
    assert init_resp["result"]["protocolVersion"] == "2025-03-26"
    assert init_resp["result"]["serverInfo"]["name"] == mcp_server.SERVER_NAME

    ping_resp = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}})
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

    tpl_resp = srv.handle_request({
        "jsonrpc": "2.0", "id": 3, "method": "resources/templates/list", "params": {}
    })
    assert tpl_resp == {"jsonrpc": "2.0", "id": 3, "result": {"resourceTemplates": []}}

    list_resp = srv.handle_request({"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": {}})
    tools_by_name = {t["name"]: t for t in list_resp["result"]["tools"]}
    assert set(tools_by_name.keys()) == {
        "canon_read",
        "context_search",
        "context_review",
        "cortex_query",
        "governance_check",
        "skill_discovery",
        "skill_run",
        "board_checkpoint",
        "board_discover",
        "board_evidence",
        "board_tasks",
        "session_info",
    }
    for name, tool in tools_by_name.items():
        ann = tool["annotations"]
        if name in {"skill_run", "board_checkpoint", "board_tasks"}:
            assert ann["readOnlyHint"] is False
        else:
            assert ann["readOnlyHint"] is True
            assert ann["destructiveHint"] is False


def test_session_info_emits_adr021_uuid_and_stable_connected_at(isolated_mcp_server) -> None:
    srv, _ = isolated_mcp_server
    resp1 = srv.handle_request({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "session_info", "arguments": {}},
    })
    resp2 = srv.handle_request({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "session_info", "arguments": {"include_audit_log": True}},
    })
    p1 = json.loads(resp1["result"]["content"][0]["text"])
    p2 = json.loads(resp2["result"]["content"][0]["text"])
    assert p1["adr_021_compliant"] is True
    assert str(uuid.UUID(p1["session_id"])) == srv.session_id
    assert p1["connected_at"] == p2["connected_at"]
    assert p2["audit_log_count"] >= 1


def test_canon_read_succeeds_writes_audit_and_blocks_traversal(isolated_mcp_server) -> None:
    srv, log_dir = isolated_mcp_server
    resp = srv.handle_request({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "canon_read", "arguments": {"file": "CONTRACT"}},
    })
    assert not resp["result"].get("isError", False)
    assert "CONTRACT" in resp["result"]["content"][0]["text"]

    audit_file = log_dir / "audit.jsonl"
    assert audit_file.exists(), "canon_read must emit an ADR-021 audit entry"
    entries = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(e.get("tool") == "canon_read" and e.get("session_id") == srv.session_id for e in entries)

    for bad_name in ("../../etc/passwd", "../AGENTS", "NONEXISTENT_CANON_FILE_XYZ"):
        bad = srv.handle_request({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "canon_read", "arguments": {"file": bad_name}},
        })
        assert bad["result"].get("isError") is True


def test_context_search_returns_decisions_and_blocks_traversal(isolated_mcp_server) -> None:
    srv, _ = isolated_mcp_server
    resp = srv.handle_request({
        "jsonrpc": "2.0", "id": 6, "method": "tools/call",
        "params": {"name": "context_search", "arguments": {"type": "decisions", "limit": 5}},
    })
    assert not resp["result"].get("isError", False)
    rows = json.loads(resp["result"]["content"][0]["text"])
    assert isinstance(rows, list) and 1 <= len(rows) <= 5
    assert any("ADR-" in r["id"] for r in rows)

    for evil_type in ("../CANON/CONSTITUTION", "../..", "/etc"):
        bad = srv.handle_request({
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": "context_search", "arguments": {"type": evil_type}},
        })
        assert bad["result"].get("isError") is True


def test_cortex_query_and_skill_discovery_live_stdlib(isolated_mcp_server) -> None:
    srv, _ = isolated_mcp_server

    cq_resp = srv.handle_request({
        "jsonrpc": "2.0", "id": 8, "method": "tools/call",
        "params": {"name": "cortex_query", "arguments": {"query": "INVARIANTS", "scope": "canon", "limit": 5}},
    })
    assert not cq_resp["result"].get("isError", False)
    cq_data = json.loads(cq_resp["result"]["content"][0]["text"])
    assert cq_data["total_matches"] > 0
    first = cq_data["results"][0]
    assert any("INVARIANTS" in r["path"] for r in cq_data["results"])
    assert isinstance(first["section"], str) and first["start_line"] >= 1
    assert len(srv._doc_cache) > 0

    inbox_resp = srv.handle_request({
        "jsonrpc": "2.0", "id": 81, "method": "tools/call",
        "params": {"name": "cortex_query", "arguments": {"query": "MCP", "scope": "inbox", "limit": 5}},
    })
    assert not inbox_resp["result"].get("isError", False)
    inbox_data = json.loads(inbox_resp["result"]["content"][0]["text"])
    assert inbox_data["total_matches"] > 0
    assert all(r["path"].startswith("INBOX/") for r in inbox_data["results"])

    # Schema validation rejects unknown keys and bad types before handler runs
    bad_schema = srv.handle_request({
        "jsonrpc": "2.0", "id": 82, "method": "tools/call",
        "params": {"name": "cortex_query", "arguments": {"query": "test", "unknown_flag": True}},
    })
    assert bad_schema["result"].get("isError") is True
    assert "Invalid arguments" in bad_schema["result"]["content"][0]["text"]

    # governance_check returns structured single-call preflight verdict
    gc_resp = srv.handle_request({
        "jsonrpc": "2.0", "id": 83, "method": "tools/call",
        "params": {"name": "governance_check", "arguments": {"include_canon_js": False}},
    })
    assert not gc_resp["result"].get("isError", False)
    gc_data = json.loads(gc_resp["result"]["content"][0]["text"])
    assert "route" in gc_data and "branch" in gc_data and isinstance(gc_data["critic_violations"], list)

    sd_resp = srv.handle_request({
        "jsonrpc": "2.0", "id": 9, "method": "tools/call",
        "params": {"name": "skill_discovery", "arguments": {"query": "mcp", "limit": 5}},
    })
    assert not sd_resp["result"].get("isError", False)
    sd_data = json.loads(sd_resp["result"]["content"][0]["text"])
    assert any(m["name"] == "mcp-toolkit" for m in sd_data["matches"])
    assert all("_TEMPLATE" not in m["skill"] for m in sd_data["matches"])


def test_skill_run_blocks_template_and_executes_live_skill(isolated_mcp_server) -> None:
    srv, _ = isolated_mcp_server

    blocked = srv.handle_request({
        "jsonrpc": "2.0", "id": 10, "method": "tools/call",
        "params": {"name": "skill_run", "arguments": {"skill": "_TEMPLATE", "input": {}}},
    })
    assert blocked["result"].get("isError") is True

    ok = srv.handle_request({
        "jsonrpc": "2.0", "id": 11, "method": "tools/call",
        "params": {
            "name": "skill_run",
            "arguments": {
                "skill": "mcp-toolkit",
                "input": {"operation": "validate_access", "agent_action": "query database"},
            },
        },
    })
    assert not ok["result"].get("isError", False)
    out = json.loads(ok["result"]["content"][0]["text"])
    assert out["recommended_mcp_tool"] == "cortex_query"


def test_error_codes_for_unknown_resource_prompt_and_validation_run_id(isolated_mcp_server) -> None:
    srv, _ = isolated_mcp_server

    bad_res = srv.handle_request({
        "jsonrpc": "2.0", "id": 12, "method": "resources/read",
        "params": {"uri": "ags://does/not/exist"},
    })
    assert bad_res["error"]["code"] == -32002

    bad_prompt = srv.handle_request({
        "jsonrpc": "2.0", "id": 13, "method": "prompts/get",
        "params": {"name": "no_such_prompt", "arguments": {}},
    })
    assert bad_prompt["error"]["code"] == -32602

    res = mcp_validation.verify_post_run_outputs("../escape")
    assert res["valid"] is False
    assert res["errors"][0]["code"] == "INVALID_RUN_ID"


def test_protocol_framing_bounds_and_header_order() -> None:
    # Header before Content-Length must still parse cleanly
    payload = b'{"jsonrpc":"2.0","id":1,"method":"ping"}'
    raw = (
        b"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n"
        + f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
        + payload
    )
    msg, mode = mcp_protocol._read_message(io.BytesIO(raw), None)
    assert mode == "framed"
    assert msg["method"] == "ping"

    # Negative and oversized Content-Length must fail closed
    with pytest.raises(ValueError, match="Negative Content-Length"):
        mcp_protocol._read_message(io.BytesIO(b"Content-Length: -5\r\n\r\n"), None)

    huge = f"Content-Length: {mcp_protocol.MAX_FRAME_BYTES + 1}\r\n\r\n".encode("ascii")
    with pytest.raises(ValueError, match="exceeds MAX_FRAME_BYTES"):
        mcp_protocol._read_message(io.BytesIO(huge), None)


def test_stdio_jsonl_roundtrip_clean_stdout_and_parse_error_response() -> None:
    """Real stdio subprocess test: zero stdout pollution and JSONL parse error returns -32700."""
    entrypoint = REPO_ROOT / "LAW" / "CONTRACTS" / "ags_mcp_entrypoint.py"
    stdin_lines = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}}),
        "{invalid json line",
        json.dumps({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "cortex_query", "arguments": {"query": "CONTRACT", "limit": 2}},
        }),
    ]) + "\n"

    proc = subprocess.run(
        [sys.executable, str(entrypoint)],
        input=stdin_lines,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 4, f"Expected 4 clean JSON-RPC lines on stdout, got: {lines}"

    responses = [json.loads(line) for line in lines]
    assert responses[0]["id"] == 1 and "result" in responses[0]
    assert responses[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}
    assert responses[2]["id"] is None and responses[2]["error"]["code"] == -32700
    assert responses[3]["id"] == 3 and not responses[3]["result"].get("isError", False)
