"""In-process governance tests for CAPABILITY/MCP/server.py (ADR-021, canon_read, audit trail)."""
from __future__ import annotations

import json
import shutil
import sys
import uuid
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from CAPABILITY.MCP import server as mcp_server


@pytest.fixture
def isolated_mcp_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Instantiate AGSServer with isolated intent + audit log directory (cleaned on teardown)."""
    intent_path = tmp_path / "intent.json"
    intent_path.write_text(
        json.dumps(
            {
                "mode": "artifact-only",
                "paths": {"read": [], "write": ["LAW/CONTRACTS/_runs"]},
                "allow_repo_write": False,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AGS_INTENT_PATH", str(intent_path))

    run_log_dir = (
        REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / f"mcp_logs_test_{uuid.uuid4().hex[:12]}"
    )
    monkeypatch.setattr(mcp_server, "LOGS_DIR", run_log_dir)

    srv = mcp_server.AGSMCPServer()
    try:
        yield srv, run_log_dir
    finally:
        shutil.rmtree(run_log_dir, ignore_errors=True)


def test_initialize_and_tools_list(isolated_mcp_server) -> None:
    srv, _ = isolated_mcp_server
    init_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert "result" in init_resp
    assert init_resp["result"]["serverInfo"]["name"] == mcp_server.SERVER_NAME

    list_resp = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"canon_read", "context_search", "session_info"}.issubset(tool_names)


def test_session_info_emits_adr021_uuid(isolated_mcp_server) -> None:
    srv, _ = isolated_mcp_server
    resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "session_info", "arguments": {}},
        }
    )
    assert resp is not None
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["adr_021_compliant"] is True
    parsed_uuid = uuid.UUID(payload["session_id"])
    assert str(parsed_uuid) == srv.session_id


def test_canon_read_succeeds_and_writes_audit_trail(isolated_mcp_server) -> None:
    srv, log_dir = isolated_mcp_server
    resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "canon_read", "arguments": {"file": "CONTRACT"}},
        }
    )
    assert resp is not None
    result = resp["result"]
    assert not result.get("isError", False)
    text = result["content"][0]["text"]
    assert "CONTRACT" in text

    audit_file = log_dir / "audit.jsonl"
    assert audit_file.exists(), "canon_read must emit an ADR-021 audit entry"
    entries = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(e.get("tool") == "canon_read" and e.get("session_id") == srv.session_id for e in entries)


def test_canon_read_rejects_traversal_and_missing_files(isolated_mcp_server) -> None:
    srv, _ = isolated_mcp_server
    for bad_name in ("../../etc/passwd", "../AGENTS", "NONEXISTENT_CANON_FILE_XYZ"):
        resp = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "canon_read", "arguments": {"file": bad_name}},
            }
        )
        assert resp is not None
        assert resp["result"].get("isError") is True


def test_context_search_returns_decisions(isolated_mcp_server) -> None:
    srv, _ = isolated_mcp_server
    resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "context_search", "arguments": {"type": "decisions"}},
        }
    )
    assert resp is not None
    assert not resp["result"].get("isError", False)
    text = resp["result"]["content"][0]["text"]
    assert "ADR-" in text
