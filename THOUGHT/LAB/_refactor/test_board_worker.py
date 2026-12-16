"""Exercise the worker contract against the same synthetic state as the CLI."""
from contextlib import redirect_stdout
import io
import json
import sqlite3
import unittest
from unittest.mock import patch

if __package__:
    from . import board_worker
else:
    import board_worker

board_api = board_worker.board_api


class Worker(unittest.TestCase):
    def test_unknown_commands_and_reader_overrides_never_access_a_database(self):
        with patch.object(board_api.frontier, "database", side_effect=AssertionError):
            for request in [None, [], {}, {"operation": "publish", "arguments": {}},
                            {"operation": "tasks", "arguments": {"reader": "ben"}},
                            {"operation": "checkpoint", "arguments": {}, "path": "alternate"}]:
                self.assertIn("error", board_worker.respond(request))

    def test_worker_shares_ack_and_claim_state_with_the_cli(self):
        self.enterContext(patch.object(board_api.board, "markdown_mode", return_value=False))
        uri = f"file:mcp-board-{id(self)}?mode=memory&cache=shared"
        store = sqlite3.connect(uri, uri=True)
        self.addCleanup(store.close)
        frontier = board_api.frontier
        store.executescript(frontier.SCHEMA + "INSERT INTO reader_bindings VALUES('worker-a','ada');")
        body = ("## 2026-12-14 | ASK-01 · Check the controls\n**For** `study`\n"
                "**From** Ben\n**To** Ada\n**State** Request\n")
        msg = board_api.board.Message(*next(board_api.board.posts(body)))
        self.enterContext(patch.object(frontier, "database", lambda preview: sqlite3.connect(uri, uri=True)))
        self.enterContext(patch.object(frontier, "messages", return_value={msg.tag: msg}))
        self.enterContext(patch.object(frontier, "inventory", return_value=set()))
        self.enterContext(patch.object(frontier, "graph_links", return_value={}))
        profile = {"agent_id": "worker-a", "identity_status": "registered"}
        self.enterContext(patch.object(board_api.identity, "resident", return_value=profile))

        def invoke(tool, **args):
            request = {"operation": tool.removeprefix("board_"), "arguments": args}
            response = board_worker.respond(json.loads(json.dumps(request)))
            self.assertIn("result", response)
            return json.loads(json.dumps(response["result"]))

        page = invoke("board_checkpoint", lanes=["study"])
        self.assertIn("ASK-01", page["alerts"][0]["key"])
        self.assertEqual(store.execute("SELECT count(*) FROM delivered").fetchone()[0], 0)
        recorded = invoke("board_checkpoint", lanes=["study"], ack=page["receipt"])
        self.assertEqual(recorded["recorded"], 1)
        with redirect_stdout(io.StringIO()) as out:
            frontier.main(["checkpoint", "ada", "--lane", "study", "--preview"])
        self.assertEqual(out.getvalue(), "No updates.\n")
        held = invoke("board_tasks", action="take", id=msg.tag)
        claim = held["claim"]
        self.assertEqual(invoke("board_tasks")["tasks"][0]["claim"], claim)
        self.assertEqual(invoke("board_tasks", action="extend", claim=claim)["owner"], "ada")
        self.assertEqual(invoke("board_tasks", action="drop", claim=claim)["status"], "RELEASED")


if __name__ == "__main__":
    unittest.main()
