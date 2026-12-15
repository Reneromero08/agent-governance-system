"""Check the production session_info dispatcher against an isolated resident table."""
import json
import os
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch

from CAPABILITY.MCP.server import AGSMCPServer
from NAVIGATION.CORTEX.network import resident_identity as identity


class ReaderIdentity(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, AGS_AGENT_ID="worker-A"))
        self.enterContext(patch.object(identity, "RESIDENT", Path(__file__).resolve()))
        self.enterContext(patch.object(AGSMCPServer, "_audit_log"))
        self.server = AGSMCPServer()

    def query(self, **options):
        response = self.server.handle_request({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "session_info", "arguments": options},
        })
        result = response["result"]
        self.assertFalse(result.get("isError"), result)
        return json.loads(result["content"][0]["text"])

    def test_registry_is_read_only_and_session_independent(self):
        connect = sqlite3.connect

        def registry(database, **kwargs):
            self.assertTrue(database.endswith("?mode=ro"))
            self.assertEqual(kwargs, {"uri": True, "timeout": 0})
            db = connect(":memory:")
            db.execute("CREATE TABLE agents (agent_id TEXT PRIMARY KEY, display_name TEXT)")
            db.executemany("INSERT INTO agents VALUES (?,?)", [("worker-A", "Same"), ("worker-B", "Same")])
            db.execute("PRAGMA query_only=ON")
            return db

        with patch.object(identity.sqlite3, "connect", side_effect=registry):
            compact = self.query(identity_only=True, include_audit_log=True)
            self.assertEqual(compact, dict(session_id=self.server.session_id, agent_id="worker-A",
                                           display_name="Same", identity_status="registered"))
            self.assertTrue(self.query()["adr_021_compliant"])
            self.server = AGSMCPServer()
            again = self.query(identity_only=True)
            self.assertNotEqual(again["session_id"], compact["session_id"])
            self.assertEqual(again["agent_id"], compact["agent_id"])
            os.environ["AGS_AGENT_ID"] = "Same"
            self.assertEqual(self.query()["identity_status"], "unknown")
            os.environ["AGS_AGENT_ID"] = "worker-a"
            self.assertIsNone(self.query()["agent_id"])

    def test_unconfigured_invalid_and_unavailable_leave_no_identity(self):
        with patch.object(identity.sqlite3, "connect", side_effect=sqlite3.OperationalError) as connect:
            for value, status in (("", "unconfigured"), (" name", "invalid"), ("worker-A", "unavailable")):
                os.environ["AGS_AGENT_ID"] = value
                info = self.query(identity_only=True)
                self.assertEqual(info["identity_status"], status)
                self.assertIsNone(info["agent_id"])
                self.assertIsNone(info["display_name"])
            connect.assert_called_once()


if __name__ == "__main__":
    unittest.main()
