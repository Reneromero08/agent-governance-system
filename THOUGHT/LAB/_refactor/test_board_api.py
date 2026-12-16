"""Exercise the shared Python API with synthetic cards and private SQLite memory."""
from contextlib import redirect_stdout
import io
import sqlite3
import unittest
from unittest.mock import patch

if __package__:
    from . import board_api as api, board_identity as identity, board_ops as ops, board_research as research
    from . import board_verify, frontier as f
    from .test_board_research import append, request, review
    from .test_frontier import note, relying, NOW
else:
    import board_api as api
    import board_identity as identity
    import board_ops as ops
    import board_research as research
    import board_verify
    import frontier as f
    from test_board_research import append, request, review
    from test_frontier import note, relying, NOW


class BoardAPI(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(api.board, "markdown_mode", return_value=False))
        self.uri = f"file:board-api-{id(self)}?mode=memory&cache=shared"
        self.db = sqlite3.connect(self.uri, uri=True)
        self.addCleanup(self.db.close)
        self.db.executescript(f.SCHEMA + """
            INSERT INTO reader_bindings VALUES('id-a','ada');
            INSERT INTO reader_bindings VALUES('id-b','ben');
        """)
        self.profile = self.enterContext(patch.object(identity, "resident", return_value={
            "agent_id": "id-a", "identity_status": "registered"}))
        self.posts = {}
        self.enterContext(patch.object(f, "messages", return_value=self.posts))
        self.enterContext(patch.object(f, "database", side_effect=self.connect))
        self.enterContext(patch.object(f, "inventory", return_value=set()))
        self.enterContext(patch.object(f, "graph_links", return_value={}))
        self.enterContext(patch.object(ops, "local_only", return_value=set()))
        self.enterContext(patch.object(f.time, "time", return_value=NOW))

    def connect(self, preview):
        db = sqlite3.connect(self.uri, uri=True)
        if preview:
            db.execute("PRAGMA query_only=ON")
        return db

    def add(self, *cards):
        self.posts.update((m.tag, m) for m in cards)

    def checkpoint(self, **kwargs):
        return api.checkpoint(["study"], **kwargs)

    def test_ack_and_cli_share_only_displayed_receipts(self):
        self.add(note("NEW-02", reply="ROOT-01"), note("ROOT-01"))
        first = self.checkpoint()
        self.assertEqual(first, self.checkpoint())
        self.assertEqual(first["pending"], 1)
        self.assertNotIn("private evidence", str(first))
        self.assertEqual(self.db.execute("SELECT * FROM delivered").fetchall(), [])
        for lanes, show_all in [(["other"], False), (["study"], True)]:
            with self.assertRaisesRegex(ValueError, "Page changed"):
                api.checkpoint(lanes, all=show_all, ack=first["receipt"])
        self.assertEqual(self.checkpoint(ack=first["receipt"]), {"recorded": 1, "pending": 1})
        with self.assertRaisesRegex(ValueError, "already recorded"):
            self.checkpoint(ack=first["receipt"])
        self.assertEqual(self.db.execute("SELECT event FROM delivered").fetchall(), [("card:NEW-02",)])
        with self.db, redirect_stdout(io.StringIO()) as out:
            f.deliver(self.db, "ada", list(f.events(self.db, "ada", ["study"], NOW)), False, None)
        self.assertIn("ROOT-01", out.getvalue())
        self.assertNotIn("NEW-02", out.getvalue())
        self.assertEqual(self.checkpoint()["alerts"], [])
        self.assertEqual(self.db.execute("SELECT runs,alerts FROM checkpoint_totals").fetchone(), (2, 2))

    def test_foreign_or_changed_page_cannot_consume_a_message(self):
        self.add(note("A-01"))
        receipt = self.checkpoint()["receipt"]
        self.profile.return_value["agent_id"] = "id-b"
        with self.assertRaises(ValueError):
            self.checkpoint(ack=receipt)
        self.profile.return_value["agent_id"] = "id-a"
        self.add(append(self.posts["A-01"], "revised evidence but same title"))
        with self.assertRaises(ValueError):
            self.checkpoint(ack=receipt)
        self.assertNotEqual(self.checkpoint()["receipt"], receipt)
        self.assertEqual(self.db.execute("SELECT * FROM delivered").fetchall(), [])

    def test_restored_warning_can_recur_and_expiry_text_is_not_an_edit(self):
        with self.db:
            self.db.execute("INSERT INTO delivered VALUES('ada','review:FIX-01','old')")
            self.db.execute("INSERT INTO leases VALUES(1,'ben','study/work.py',?)", (NOW + 100,))
        first = self.checkpoint()
        self.assertIn("LEASE", str(first["alerts"]))
        with patch.object(f.time, "time", return_value=NOW + 3):
            self.checkpoint(ack=first["receipt"])
        self.assertEqual(self.db.execute("SELECT event FROM delivered").fetchall(), [("lease:1",)])

    def test_no_ambient_or_unbound_identity_can_read_or_write_personal_state(self):
        self.add(note("ASK-01", "Request", to="Ada"))
        for agent in (None, "unknown"):
            self.profile.return_value["agent_id"] = agent
            with self.assertRaises(ValueError):
                self.checkpoint()
            with self.assertRaises(ValueError):
                api.tasks("take", id="ASK-01")
            self.assertEqual(api.tasks()["tasks"][0]["status"], "READY")
        self.assertEqual(self.db.execute("SELECT * FROM task_claims").fetchall(), [])

    def test_task_reservations_ownership_prerequisites_and_release(self):
        source = note("SRC-01", lane="other")
        task = request("ASK-02", "verified", source)
        self.add(source, task)
        self.assertEqual(api.tasks(lanes=["study"])["tasks"][0]["status"], "WAIT")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            api.tasks("take", id=task.tag)
        self.add(review(source))
        self.assertEqual(api.tasks()["tasks"][0]["status"], "READY")
        held = api.tasks("take", id=task.tag, minutes=1)
        self.assertEqual(held["owner"], "ada")
        self.assertEqual(held["expires"], NOW + 60)
        number = held["claim"]
        self.assertEqual(api.tasks()["tasks"][0]["claim"], number)
        self.profile.return_value["agent_id"] = "id-b"
        with self.assertRaisesRegex(ValueError, "foreign"):
            api.tasks("drop", claim=number)
        self.profile.return_value["agent_id"] = "id-a"
        self.assertEqual(api.tasks("extend", claim=number, minutes=2)["expires"], NOW + 120)
        self.assertEqual(api.tasks("drop", claim=number)["status"], "RELEASED")
        self.assertEqual(api.tasks()["tasks"][0]["status"], "AVAILABLE")
        with self.assertRaises(ValueError):
            api.tasks("drop", claim=number)

    def test_discovery_evidence_expansions_and_local_peer_checks(self):
        parent = append(note("SAGE-20261214010000"), "unusual holdout")
        child = relying(note("PEER-20261214020000", author="Ben", reply=parent.tag, lane="remote"), parent)
        mention = append(note("FIX-03", lane="remote"), "See " + parent.tag)
        self.add(parent, child, mention)
        with patch.object(ops, "local_only", return_value={child.tag}), \
                patch.object(research, "similarities", side_effect=AssertionError):
            hits = api.discover("holdout", lanes=["study"], related=True)
        self.assertEqual([m["id"] for m in hits["matches"]], [parent.tag])
        self.assertEqual([e["kind"] for e in hits["links"]], ["reply+pinned", "mention"])
        self.assertTrue(hits["related"][0]["local"])
        self.assertNotIn("private evidence", str(hits))
        brief = api.evidence(parent.tag)
        self.assertNotIn("card", brief)
        self.assertEqual(brief["version"], parent.version)
        full = api.evidence(parent.tag, expand=["impact", "card"])
        self.assertEqual(full["card"], parent.body)
        self.assertEqual([m["id"] for m in full["downstream"]], [child.tag])
        self.add(append(parent, "revision"))
        self.assertIn("recheck", api.evidence(child.tag))
        with self.assertRaisesRegex(ValueError, "Review"):
            api.evidence(child.tag, expand=["verify"])

    def test_registered_verification_and_model_fallback_are_explicit(self):
        msg = append(note("A-01"), "**Artifact** " + "a"*40 + " folder/file.py")
        self.add(msg)
        with patch.object(board_verify, "inventory", return_value={"folder/file.py": "a"*40}):
            result = api.evidence(msg.tag, expand=["verify"])
            self.assertEqual(result["receipt"]["status"], "artifacts-match")
            with patch.object(research, "similarities", side_effect=ValueError("offline")):
                data = api.discover("private", semantic=True)
            self.assertEqual(data["matches"][0]["id"], msg.tag)
            self.assertIn("Using word overlap", data["warnings"][0])

    def test_bad_draft_warning_reaches_reader_without_consuming_other_cards(self):
        def live(*, warn):
            warn("skipping BAD-01")
            return {"GOOD-02": note("GOOD-02")}

        with patch.object(f, "messages", side_effect=live):
            data = self.checkpoint()
        self.assertEqual(data["warnings"], ["skipping BAD-01"])
        self.assertEqual(data["alerts"][0]["key"], "card:GOOD-02")

    def test_invalid_combinations_cannot_write(self):
        for args in (dict(action="list", claim=1), dict(action="take"), dict(action="drop", claim=1, minutes=2),
                     dict(action="take", id="ASK-01", minutes=0), dict(action="extend", id="A-01"),
                     dict(action="post")):
            with self.assertRaises(ValueError):
                api.tasks(**args)
        for lanes in ([], ["../"], ["/absolute"]):
            with self.assertRaises(ValueError):
                api.checkpoint(lanes)
        with self.assertRaises(ValueError):
            api.evidence("X-01", expand=["run"])


if __name__ == "__main__":
    unittest.main()
