#!/usr/bin/env python3
"""Tests for CAPABILITY/SKILLS/mcp-toolkit/."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SKILL_DIR = REPO_ROOT / "CAPABILITY" / "SKILLS" / "mcp-toolkit"
FIXTURES_DIR = SKILL_DIR / "fixtures"


@pytest.fixture
def mock_writer() -> MagicMock:
    writer = MagicMock()
    writer.mkdir_auto = MagicMock()
    writer.write_auto = MagicMock()
    return writer


@pytest.fixture
def basic_input_fixture() -> Dict[str, Any]:
    fixture_path = FIXTURES_DIR / "basic" / "input.json"
    assert fixture_path.exists(), f"Basic fixture missing: {fixture_path}"
    return json.loads(fixture_path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class TestMcpToolkitOperations:
    def test_validate_access_operation(self, tmp_path: Path, mock_writer: MagicMock) -> None:
        mod = importlib.import_module("CAPABILITY.SKILLS.mcp-toolkit.run")
        payload = {
            "operation": "validate_access",
            "agent_action": "querying database for symbols",
            "agent_code_snippet": "",
        }
        rc = mod.op_validate_access(payload, tmp_path / "out.json", mock_writer)
        assert rc == 0
        written = json.loads(mock_writer.write_auto.call_args[0][1])
        assert written["validation_passed"] is True
        assert written["recommended_mcp_tool"] == "cortex_query"

    def test_verify_extension_passes_when_checks_pass(
        self, tmp_path: Path, mock_writer: MagicMock
    ) -> None:
        mod = importlib.import_module("CAPABILITY.SKILLS.mcp-toolkit.run")
        with patch.object(mod, "_run_python_script", return_value={"ok": True, "returncode": 0}):
            rc = mod.op_verify_extension(
                {"operation": "verify_extension", "client": "claude"},
                tmp_path / "out.json",
                mock_writer,
            )
        assert rc == 0
        written = json.loads(mock_writer.write_auto.call_args[0][1])
        assert written["ok"] is True
        assert "instructions" in written

    def test_smoke_fails_closed_when_check_fails(
        self, tmp_path: Path, mock_writer: MagicMock
    ) -> None:
        mod = importlib.import_module("CAPABILITY.SKILLS.mcp-toolkit.run")
        with patch.object(mod, "_run_python_script", return_value={"ok": False, "returncode": 1}):
            rc = mod.op_smoke({"operation": "smoke"}, tmp_path / "out.json", mock_writer)
        assert rc == 1
        written = json.loads(mock_writer.write_auto.call_args[0][1])
        assert written["ok"] is False

    def test_precommit_dry_run(self, tmp_path: Path, mock_writer: MagicMock) -> None:
        mod = importlib.import_module("CAPABILITY.SKILLS.mcp-toolkit.run")
        rc = mod.op_precommit(
            {"operation": "precommit", "dry_run": True},
            tmp_path / "out.json",
            mock_writer,
        )
        assert rc == 0
        written = json.loads(mock_writer.write_auto.call_args[0][1])
        assert written["ok"] is True
        assert all(c.get("skipped") is True for c in written["checks"].values())


class TestMcpToolkitErrors:
    @pytest.mark.parametrize(
        "payload,expected_msg",
        [
            ({"operation": "nonexistent"}, "Unknown operation"),
            ({}, "'operation' field is required"),
            ({"operation": ""}, "'operation' field is required"),
        ],
    )
    def test_invalid_inputs_return_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], payload: dict, expected_msg: str
    ) -> None:
        mod = importlib.import_module("CAPABILITY.SKILLS.mcp-toolkit.run")
        in_path = tmp_path / "in.json"
        _write_json(in_path, payload)
        rc = mod.main(in_path, tmp_path / "out.json")
        assert rc == 1
        assert expected_msg in capsys.readouterr().out

    def test_invalid_json_returns_error(self, tmp_path: Path) -> None:
        mod = importlib.import_module("CAPABILITY.SKILLS.mcp-toolkit.run")
        bad = tmp_path / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        assert mod.main(bad, tmp_path / "out.json") == 1


class TestMcpToolkitValidateAccess:
    def test_detects_database_and_file_patterns(self, tmp_path: Path, mock_writer: MagicMock) -> None:
        mod = importlib.import_module("CAPABILITY.SKILLS.mcp-toolkit.run")

        mod.op_validate_access(
            {"operation": "validate_access", "agent_action": "SELECT * FROM symbols"},
            tmp_path / "out1.json",
            mock_writer,
        )
        assert json.loads(mock_writer.write_auto.call_args[0][1])["recommended_mcp_tool"] == "cortex_query"

        mod.op_validate_access(
            {"operation": "validate_access", "agent_action": "read_file LAW/CANON/CONSTITUTION/CONTRACT.md"},
            tmp_path / "out2.json",
            mock_writer,
        )
        assert json.loads(mock_writer.write_auto.call_args[0][1])["recommended_mcp_tool"] == "canon_read"

    def test_calculates_token_waste_metrics(self, tmp_path: Path, mock_writer: MagicMock) -> None:
        mod = importlib.import_module("CAPABILITY.SKILLS.mcp-toolkit.run")
        mod.op_validate_access(
            {
                "operation": "validate_access",
                "agent_action": "query database",
                "agent_code_snippet": "x = 1\n" * 100,
            },
            tmp_path / "out.json",
            mock_writer,
        )
        written = json.loads(mock_writer.write_auto.call_args[0][1])
        assert written["token_waste_detected"] is True
        assert written["token_waste_metrics"]["code_tokens"] > 0


class TestMcpToolkitFixturesAndRegistry:
    def test_basic_fixture_runs_and_matches_operations(
        self, tmp_path: Path, mock_writer: MagicMock, basic_input_fixture: Dict[str, Any]
    ) -> None:
        mod = importlib.import_module("CAPABILITY.SKILLS.mcp-toolkit.run")
        expected_ops = {"validate_access", "verify_extension", "smoke", "precommit"}
        assert set(mod.OPERATIONS.keys()) == expected_ops
        assert all(callable(fn) for fn in mod.OPERATIONS.values())

        op_name = basic_input_fixture["operation"]
        assert op_name in mod.OPERATIONS
        assert mod.OPERATIONS[op_name](basic_input_fixture, tmp_path / "out.json", mock_writer) == 0
