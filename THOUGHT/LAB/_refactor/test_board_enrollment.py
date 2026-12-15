"""Checkpoint enrollment against isolated SQLite databases, no live identities or history."""
from contextlib import closing, contextmanager, redirect_stderr, redirect_stdout
import io
import os
import sqlite3
import unittest
from unittest.mock import patch

if __package__:
    from . import board_identity as identity, frontier as f
else:
    import board_identity as identity
    import frontier as f


class Enrollment(unittest.TestCase):
    def setUp(self):
        self.board = f"file:frontier-{id(self)}?mode=memory&cache=shared"
        self.db = sqlite3.connect(self.board, uri=True)
        self.addCleanup(self.db.close)
        self.db.executescript(f.SCHEMA)
        self.registry = sqlite3.connect(":memory:", uri=True)
        self.addCleanup(self.registry.close)
        self.registry.executescript("""
            CREATE TABLE agents(agent_id TEXT PRIMARY KEY, display_name TEXT,
                                created_at TEXT NOT NULL, last_active TEXT NOT NULL);
            INSERT INTO agents VALUES('other','ada','original','original');
        """)
        self.registry.execute("ATTACH DATABASE ? AS frontier", (self.board,))
        self.enterContext(patch.dict(os.environ, AGS_AGENT_ID=""))
        self.enterContext(patch.object(f, "database", side_effect=self.connection))
        self.enterContext(patch.object(identity, "enrollment_connection", side_effect=self.transaction))
        self.enterContext(patch.object(identity, "registered", side_effect=self.registered))
        self.items = [f.Event(1, "card:X-01", "v1", "finding")]
        self.enterContext(patch.object(f, "events", return_value=self.items))

    def connection(self, preview):
        db = sqlite3.connect(self.board, uri=True)
        if preview:
            db.execute("PRAGMA query_only=ON")
        return db

    @contextmanager
    def transaction(self, db):
        self.assertFalse(db.in_transaction)
        with self.registry:
            yield self.registry

    def registered(self, agent):
        return bool(self.registry.execute("SELECT 1 FROM agents WHERE agent_id=?", (agent,)).fetchone())

    def cli(self, *args):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            f.main(list(args))
        self.warning = err.getvalue()
        return out.getvalue()

    def test_existing_reader_keeps_every_row_and_repeated_checkpoint_is_quiet(self):
        self.db.executescript("""
            INSERT INTO delivered VALUES('ada','card:X-01','v1');
            INSERT INTO watches VALUES('ada','overlap');
            INSERT INTO subscriptions VALUES('ada','area/study');
            INSERT INTO pins VALUES('ada','X-01','a','v1','sha');
            INSERT INTO leases VALUES(1,'ada','a',1000);
            INSERT INTO task_claims VALUES(1,'ASK-01','v2','ada',1000);
        """)

        def history():
            return [self.db.execute(f"SELECT * FROM {table}").fetchall() for table in
                    ("delivered", "watches", "subscriptions", "pins", "leases", "task_claims")]

        before = history()
        self.assertEqual(self.cli("checkpoint", " Ada "), "No updates.\n")
        self.assertEqual(self.warning, "")
        agent = self.cli("identity", "Ada", "--agent-id").strip()
        self.assertTrue(agent.startswith("lab-"))
        self.assertEqual(identity.bindings(self.db), {agent: "ada"})
        self.assertIn("registered · From ada · bound", self.cli("identity", "Ada"))
        with patch.object(identity, "enrollment_connection", side_effect=AssertionError):
            self.assertEqual(self.cli("checkpoint", "ADA"), "No updates.\n")
        self.assertEqual(history(), before)
        self.assertEqual(self.registry.execute("SELECT last_active FROM agents WHERE agent_id='other'").fetchone(),
                         ("original",))
        self.items[0] = f.Event(1, "card:X-01", "v2", "revision")
        self.assertEqual(self.cli("checkpoint", "ada"), "revision\n")
        self.assertEqual(self.cli("checkpoint", "ada"), "No updates.\n")

    def test_previews_explanations_status_and_opt_out_do_not_enroll(self):
        self.items[0] = f.Event(1, "card:X-01", "v1", "finding", why="linked")
        self.assertIn("unbound", self.cli("identity", "Ada"))
        self.assertEqual(self.cli("checkpoint", "Ada", "--preview"), "finding\n")
        self.assertEqual(self.cli("checkpoint", "Ada", "--explain", "X-01"), "linked\n")
        self.assertEqual(self.db.execute("SELECT * FROM delivered").fetchall(), [])
        self.assertEqual(self.cli("checkpoint", "Ada", "--no-enroll"), "finding\n")
        self.assertEqual(identity.bindings(self.db), {})
        self.assertEqual(self.registry.execute("SELECT count(*) FROM agents").fetchone(), (1,))

    def test_rollback_after_resident_insert_and_retry_preserves_delivery(self):
        self.db.execute("CREATE TRIGGER fail_binding BEFORE INSERT ON reader_bindings "
                        "BEGIN SELECT RAISE(ABORT, 'synthetic failure'); END")
        self.assertEqual(self.cli("checkpoint", "Ada"), "finding\n")
        self.assertIn("deferred", self.warning)
        self.assertEqual(self.registry.execute("SELECT count(*) FROM agents").fetchone(), (1,))
        self.assertEqual(identity.bindings(self.db), {})
        self.db.execute("DROP TRIGGER fail_binding")
        self.assertEqual(self.cli("checkpoint", "Ada"), "No updates.\n")
        self.assertEqual(self.registry.execute("SELECT count(*) FROM agents").fetchone(), (2,))
        self.assertEqual(list(identity.bindings(self.db).values()), ["ada"])

    def test_new_name_and_parenthetical_history_never_get_folded_into_one(self):
        for reader in ("ada", "ada research", "ada (lab)"):
            self.assertEqual(self.cli("checkpoint", reader), "finding\n")
        self.assertEqual(set(identity.bindings(self.db).values()), {"ada", "ada research", "ada (lab)"})
        self.assertEqual(self.registry.execute("SELECT count(*) FROM agents").fetchone(), (4,))
        before = identity.bindings(self.db)
        key = self.cli("identity", "ada (lab)", "--agent-id").strip()
        self.cli("identity", "ada (lab)", "--unbind", key)
        with patch.object(identity, "resident", return_value=dict(agent_id=key, identity_status="registered")):
            self.cli("identity", "ada (lab)", "--bind", key)
        self.assertEqual(identity.bindings(self.db), before)

    def test_unbind_pauses_automatic_enrollment_until_confirmed_rebind(self):
        self.cli("checkpoint", "Ada")
        agent = self.cli("identity", "Ada", "--agent-id").strip()
        self.assertIn("paused", self.cli("identity", "Ada", "--unbind", agent))
        self.assertEqual(self.cli("checkpoint", "ada"), "No updates.\n")
        self.assertEqual(identity.bindings(self.db), {})
        self.assertTrue(self.registered(agent))
        with patch.object(identity, "resident", return_value=dict(agent_id=agent, identity_status="registered")):
            self.cli("checkpoint", "ada")
            self.assertTrue(identity.paused(self.db, "ada"))
            self.assertEqual(identity.bindings(self.db), {})
            self.cli("identity", "Ada", "--bind", agent)
            self.assertFalse(identity.paused(self.db, "ada"))
            self.assertEqual(self.cli("checkpoint", "Renamed"), "No updates.\n")
            self.assertEqual(identity.bindings(self.db), {agent: "ada"})

    def test_existing_launcher_uses_registered_id_and_unknown_id_cannot_claim_history(self):
        with patch.object(identity, "resident", return_value=dict(agent_id=None, identity_status="unknown")):
            self.assertEqual(self.cli("checkpoint", "Ada"), "finding\n")
            self.assertEqual(identity.bindings(self.db), {})
        with patch.object(identity, "resident", return_value=dict(agent_id="other", identity_status="registered")):
            self.assertEqual(self.cli("checkpoint", "Ada"), "No updates.\n")
            self.assertEqual(self.cli("checkpoint", "New display"), "No updates.\n")
            self.assertEqual(self.cli("identity", "ada", "--agent-id"), "other\n")
        self.assertEqual(identity.bindings(self.db), {"other": "ada"})
        self.assertEqual(self.registry.execute("SELECT * FROM agents").fetchall(),
                         [("other", "ada", "original", "original")])

    def test_racing_launcher_bind_and_failed_output_leave_no_wrong_receipt(self):
        with self.db:
            self.db.execute("INSERT INTO reader_bindings VALUES('other','ada')")
        with self.assertRaises(ValueError), self.db:
            f.deliver(self.db, "ben", self.items, False, None, launcher_id="other")
        with self.assertRaises(BrokenPipeError), self.db, patch("builtins.print", side_effect=BrokenPipeError):
            f.deliver(self.db, "ben", self.items, False, None, launcher_id="ben-id")
        self.assertEqual(identity.bindings(self.db), {"other": "ada"})
        self.assertEqual(self.db.execute("SELECT * FROM delivered").fetchall(), [])

    def test_legacy_preview_and_unavailable_registry_are_read_only(self):
        with closing(sqlite3.connect(":memory:")) as old:
            old.execute("PRAGMA query_only=ON")
            self.assertFalse(identity.paused(old, "ada"))
            self.assertEqual(identity.reader_profile(old, "ada")["identity_status"], "unconfigured")
        self.cli("checkpoint", "Ada")
        original = identity.bindings(self.db)
        with patch.object(identity, "registered", side_effect=sqlite3.OperationalError):
            self.assertIn("unavailable", self.cli("identity", "ada"))
            with self.assertRaises(SystemExit):
                self.cli("identity", "ada", "--agent-id")
            self.assertEqual(self.cli("checkpoint", "ada"), "No updates.\n")
        self.assertEqual(identity.bindings(self.db), original)


if __name__ == "__main__":
    unittest.main()
