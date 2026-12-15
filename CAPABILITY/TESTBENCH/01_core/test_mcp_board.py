"""No live board reads, claims, enrollment, audit writes or network services."""
import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft7Validator

from CAPABILITY.MCP.server import AGSMCPServer, BOARD_TOOLS


class BoardTools(unittest.TestCase):
    def setUp(self):
        self.server = AGSMCPServer()
        self.audit = self.enterContext(patch.object(self.server, "_audit_log"))

    def call(self, name, args):
        response = self.server.handle_request({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": name, "arguments": args},
        })
        self.assertIn("result", response)
        return response["result"]

    def test_declared_tools_dispatch_compact_json_and_redact_local_content(self):
        listed = self.server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        tools = {t["name"]: t for t in listed["result"]["tools"]}
        self.assertEqual(set(tools), set(self.server.tool_handlers))
        cases = {
            "board_checkpoint": {"lanes": ["study"], "ack": "a"*64},
            "board_discover": {"query": "private question", "related": True},
            "board_evidence": {"id": "RESULT-01", "expand": ["verify", "impact"]},
            "board_tasks": {"action": "extend", "claim": 12, "minutes": 5},
        }
        self.assertEqual(set(cases), set(BOARD_TOOLS))
        for name, args in cases.items():
            with self.subTest(name=name):
                Draft7Validator.check_schema(tools[name]["inputSchema"])
                self.assertEqual(tools[name]["annotations"]["readOnlyHint"],
                                 name in ("board_discover", "board_evidence"))
                response = subprocess.CompletedProcess([], 0, stdout='{"result":{"private":"Δ"}}'.encode())
                with patch.object(subprocess, "run", return_value=response) as tool, \
                        redirect_stdout(io.StringIO()) as output:
                    result = self.call(name, args)
                self.assertEqual(output.getvalue(), "")
                self.assertEqual(result["content"], [{"type": "text", "text": '{"private":"Δ"}'}])
                tool.assert_called_once()
                cmd = tool.call_args.args[0]
                opts = tool.call_args.kwargs
                lab = Path(__file__).resolve().parents[3] / "THOUGHT" / "LAB"
                self.assertEqual(cmd, [sys.executable, "-IB", str(lab / "_refactor" / "board_worker.py")])
                self.assertEqual(opts["cwd"], lab)
                self.assertFalse(opts.get("shell"))
                self.assertEqual(json.loads(opts["input"]), {"operation": BOARD_TOOLS[name], "arguments": args})
                self.assertEqual(self.audit.call_args.args[:4], (name, {}, "success", None))

    def test_schema_rejects_identity_overrides_and_bad_actions_before_execution(self):
        for name, args in [
                ("board_checkpoint", {"lanes": ["study"], "reader": "other"}),
                ("board_checkpoint", {"lanes": []}),
                ("board_checkpoint", {"lanes": ["study"], "ack": "yesterday"}),
                ("board_discover", {"query": "private", "semantic": 1}),
                ("board_evidence", {"id": "../other"}),
                ("board_evidence", {"id": "A-01", "expand": ["run"]}),
                ("board_tasks", {"action": "publish"}),
                ("board_tasks", {"action": "take", "id": "A-01", "agent_id": "other"}),
                ("board_tasks", {"action": "extend", "claim": 0}),
                ("board_tasks", {"action": "take", "minutes": 1441}),
        ]:
            with self.subTest(name=name, args=args), patch.object(self.server, "_board_result") as execute:
                self.assertTrue(self.call(name, args)["isError"])
                execute.assert_not_called()
                self.assertEqual(self.audit.call_args.args[:4], (name, {}, "error", None))

    def test_quarantine_blocks_all_changes_but_keeps_reads_available(self):
        with patch.object(Path, "exists", return_value=True), \
                patch.object(self.server, "_board_result", return_value={"content": []}) as execute:
            for name, args in [
                    ("board_checkpoint", {"lanes": ["study"], "ack": "1"*64}),
                    ("board_tasks", {"action": "take", "id": "A-01"}),
                    ("board_tasks", {"action": "extend", "claim": 1}),
                    ("board_tasks", {"action": "drop", "claim": 1}),
            ]:
                result = self.call(name, args)
                self.assertTrue(result["isError"])
                self.assertIn("quarantine", result["content"][0]["text"])
            execute.assert_not_called()
            for name, args in [("board_checkpoint", {"lanes": ["study"]}), ("board_tasks", {}),
                               ("board_discover", {"query": "study"}), ("board_evidence", {"id": "A-01"})]:
                self.assertFalse(self.call(name, args).get("isError"))
            self.assertEqual(execute.call_count, 4)

    def test_notifications_cannot_consume_a_page_or_take_work(self):
        with patch.object(self.server, "_board_result") as execute:
            for name, args in [("board_checkpoint", {"lanes": ["study"], "ack": "e"*64}),
                               ("board_tasks", {"action": "take", "id": "A-01"})]:
                result = self.server.handle_request({
                    "jsonrpc": "2.0", "method": "tools/call", "params": {"name": name, "arguments": args}
                })
                self.assertIsNone(result)
            execute.assert_not_called()

    def test_unconfigured_server_cannot_use_a_reader_from_arguments(self):
        with patch.dict(os.environ, AGS_AGENT_ID=""):
            for name, args in [("board_checkpoint", {"lanes": ["study"]}),
                               ("board_tasks", {"action": "take", "id": "A-01"})]:
                result = self.call(name, args)
                self.assertTrue(result["isError"])
                self.assertIn("AGS_AGENT_ID", result["content"][0]["text"])

    def test_bad_worker_responses_fail_closed_and_keep_stderr_private(self):
        for code, stdout in [(1, b""), (0, b"bad"), (0, b'{"result":[]}'),
                             (0, b'{"result":{},"error":"other"}')]:
            proc = subprocess.CompletedProcess([], code, stdout=stdout, stderr=b"private worker stderr")
            with patch.object(subprocess, "run", return_value=proc):
                response = self.call("board_tasks", {})
                self.assertTrue(response["isError"])
                self.assertNotIn("private worker", str(response))

    def test_wrong_lab_marker_never_launches_worker(self):
        with patch.object(Path, "read_bytes", return_value=b"other"), patch.object(subprocess, "run") as run:
            self.assertTrue(self.call("board_tasks", {})["isError"])
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
