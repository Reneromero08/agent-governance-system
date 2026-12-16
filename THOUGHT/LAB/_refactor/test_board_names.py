"""Owner-confirmed addresses, advisory routing and targeted recovery on isolated ledgers."""
from contextlib import closing
import sqlite3
import unittest
from unittest.mock import patch

if __package__:
    from . import frontier as f, board_api as api, board_names as names
    from .test_board_checkpoint import IsolatedBoard
    from .test_board_research import append
    from .test_frontier import note, relying
else:
    import frontier as f
    import board_api as api
    import board_names as names
    from test_board_checkpoint import IsolatedBoard
    from test_board_research import append
    from test_frontier import note, relying


class Addresses(IsolatedBoard):
    def setUp(self):
        super().setUp()
        self.db.executescript("""
            INSERT INTO reader_bindings VALUES('worker-a','ada'),('worker-b','ben');
            INSERT INTO delivered VALUES('retired','card:OLD-01','old');
            INSERT INTO pins VALUES('pinner','PIN-01','private','x','y');
        """)

    def choose(self, *labels, reader="Ada", error=False):
        args = ["name", reader, labels[0]]
        for alias in labels[1:]:
            args.extend(["--also", alias])
        return self.cli(*args, error=error)

    def test_exact_launcher_only_no_display_lookup_or_identity_change(self):
        before = self.delivered()
        self.choose("Opal", reader="Ben", error=True)
        self.profile.update(agent_id=None, identity_status="unconfigured")
        with patch.object(f.identity, "registered", return_value=True):
            self.choose("Opal", error=True)
        self.profile.update(agent_id="worker-a", identity_status="unavailable")
        self.choose("Opal", error=True)
        self.assertEqual(names.directory(self.db), {})
        self.profile.update(identity_status="registered")
        self.choose("Opal", "Opal Lab")
        self.assertEqual(self.delivered(), before)
        self.assertEqual(f.identity.bindings(self.db), {"worker-a": "ada", "worker-b": "ben"})
        result = self.cli("names")[0]
        self.assertIn("Opal, Opal Lab · From ada", result)
        self.assertNotIn("worker-a", result)
        self.assertNotIn("private", result)
        self.assertIn("Delivery names · Opal", self.cli("identity", "Ada")[0])

    def test_atomic_conflicts_history_and_existing_authors(self):
        self.add(note("OLD-02", author="Keeper (other)"))
        self.choose("Opal")
        for invalid in ("beN", "Retired", "pinner", "Keeper", "null", "undefined", "$NAME", "Open", "a,b", ""):
            self.choose("New", invalid, error=True)
        self.choose("Mixed", "miXed", error=True)
        self.profile["agent_id"] = "worker-b"
        self.choose("opal", reader="Ben", error=True)
        self.assertEqual(names.directory(self.db), {"ada": ["Opal"]})
        self.choose("Ben", reader="Ben")
        self.assertEqual(names.directory(self.db)["ben"], ["Ben"])

    def test_no_second_inbox_no_alias_rebinding(self):
        self.choose("Opal")
        self.profile.update(agent_id=None, identity_status="unconfigured")
        self.cli("checkpoint", "Opal", error=True)
        self.cli("watch", "Opal", "a topic", error=True)
        self.enroll.assert_not_called()
        self.profile.update(agent_id="new-agent", identity_status="registered")
        self.cli("identity", "Opal", "--bind", "new-agent", error=True)
        self.cli("checkpoint", "Opal", error=True)
        self.assertIsNone(f.identity.bound_id(self.db, "opal"))

    def test_unbind_and_different_binding_cannot_inherit_names(self):
        self.choose("Opal")
        self.cli("identity", "Ada", "--unbind", "worker-a")
        self.assertEqual(names.directory(self.db), {})
        self.profile["agent_id"] = "worker-c"
        self.cli("identity", "Ada", "--bind", "worker-c")
        self.assertEqual(names.directory(self.db), {})
        self.choose("Opal", error=True)
        self.add(note("NEW-01", to="Opal", lane="far"))
        self.assertNotIn("NEW-01", self.page())

    def test_new_mail_only_once_shared_with_mcp_and_unchanged_authority(self):
        self.choose("Opal", "Quartz")
        self.add(note("MAIL-01", to="Neon, OPAL and Quartz", lane="far"),
                 note("MISS-02", to="Opaline, neo-quartz", lane="far"),
                 note("ME-03", author="Ada", to="Quartz", lane="far"))
        data = api.checkpoint(["study"])
        self.assertEqual([e["key"] for e in data["alerts"]], ["card:MAIL-01"])
        api.checkpoint(["study"], ack=data["receipt"])
        self.assertEqual(self.page(), "No updates.\n")
        self.add(note("ASK-01", "Request", to="Opal", lane="far"))
        self.assertIn("ASK-01", self.page())
        self.cli("take", "Ada", "ASK-01", error=True)
        self.assertEqual(self.db.execute("SELECT count(*) FROM task_claims").fetchone(), (0,))

    def test_preview_is_targeted_scoped_and_never_consumes_other_alerts(self):
        self.add(note("OLD-20261214115959", to="Quartz", lane="far"),
                 note("NEW-20261214120100", to="Opal and Quartz", lane="far"),
                 note("OTHER-01"), note("ELSE-01", to="not me", lane="far"))
        self.choose("Opal", "Quartz")
        before = self.delivered()
        normal = self.page()
        self.assertIn("OTHER-01", normal)
        self.assertIn("RECOVER 2", normal)
        self.assertNotIn("NEW-20261214120100", normal)
        opts = ["--recover", "--after", "20261214120000"]
        preview = self.page(*opts)
        self.assertIn("NEW-20261214120100", preview)
        self.assertNotIn("OLD-", preview)
        self.assertNotIn("OTHER-", preview)
        self.assertEqual(before, self.delivered())
        token = preview.split()[-1]
        self.page("--recover", "--ack", token, error=True)
        self.page("--ack", token, error=True)
        self.page(*opts, "--ack", token)
        self.page(*opts, "--ack", token, error=True)
        self.assertEqual(self.page(*opts), "No updates.\n")
        self.assertIn("OTHER-01", self.page())
        self.assertIn("OLD-20261214115959", self.page("--recover"))
        self.assertIn(("ada", "card:NEW-20261214120100"), self.delivered())

    def test_revision_routes_normally_and_a_changed_preference_invalidates_receipts(self):
        old = note("OLD-01", to="Opal", lane="far")
        self.add(old)
        self.choose("Opal")
        token = self.page("--recover").split()[-1]
        self.add(append(old, "revision"))
        self.page("--recover", "--ack", token, error=True)
        self.choose("Opal")
        self.assertIn("OLD-01", self.page())
        self.assertEqual(self.page("--recover"), "No updates.\n")
        token = self.page().split()[-1]
        self.choose("Jade", "Opal")
        self.page("--ack", token, error=True)
        self.choose("Jade")
        self.assertNotIn("OLD-01", self.page())
        self.profile["agent_id"] = "worker-b"
        self.choose("Opal", reader="Ben", error=True)

    def test_prior_deliveries_drift_and_qualified_names(self):
        self.db.executescript("UPDATE reader_bindings SET reader='ada (group)' WHERE agent_id='worker-a';")
        src = note("SRC-01", lane="far")
        seen = note("SEEN-01", to="Opal", lane="far")
        self.add(append(src, "changed"), relying(note("FIX-01", to="Opal", lane="far"), src),
                 seen, note("SELF-01", author="Ada (group)", to="Opal", lane="far"))
        with self.db:
            self.db.execute("INSERT INTO delivered VALUES(?,?,?)", ("ada (group)", "card:SEEN-01", seen.version))
        self.choose("Opal", reader="Ada (group)")
        text = self.page("--recover", reader="Ada (group)")
        self.assertIn("RECHECK FIX-01", text)
        self.assertNotIn("SEEN-", text)
        self.assertNotIn("SELF-", text)

    def test_setup_prompt_is_once_and_legacy_databases_remain_readable(self):
        self.profile["agent_id"] = "worker-b"
        self.choose("Sapphire", reader="Ben")
        self.profile["agent_id"] = "worker-a"
        invite = self.page()
        self.assertIn("Choose your own", invite)
        self.page("--ack", invite.split()[-1])
        self.assertEqual(self.page(), "No updates.\n")
        with closing(sqlite3.connect(":memory:")) as legacy:
            self.assertEqual(names.directory(legacy), {})
            self.assertEqual(names.routes(legacy, "ada", {}), (set(), set()))

    def test_sender_diagnostic_and_staged_advisory(self):
        self.choose("Opal")
        hits, missing = names.diagnostics(self.db, "Opal, Ben and Ruby")
        self.assertEqual((hits, missing), (["ada", "ben"], ["Ruby"]))
        self.assertIn("Ruby", self.cli("route", "Opal, Ben and Ruby")[0])
        card = note("MSG-01", to="Opal and Ruby")
        with patch.object(f.ops, "staged_paths", return_value={"_refactor/handoffs/MSG-01.md"}), \
                patch.object(f.board, "staged_board", return_value=card.body):
            with patch.object(f.board, "markdown_mode", return_value=False):
                out = self.cli("preflight")[0]
            with patch.object(f.board, "markdown_mode", return_value=True):
                paused = self.cli("preflight")[0]
        self.assertIn("TO MSG-01 no registered direct match for Ruby", out)
        self.assertNotIn("no registered direct match", paused)
        self.assertNotIn("board.py name", paused)
        self.assertIn("EVIDENCE MSG-01", paused)

    def test_qualified_sender_and_two_word_address_with_conjunction(self):
        self.db.executescript("UPDATE reader_bindings SET reader='ben (red and blue)' WHERE agent_id='worker-b';")
        self.choose("Sand and Sea")
        found, missing = names.diagnostics(self.db, "Sand and Sea, Ben (Red and Blue) and Unclaimed")
        self.assertEqual(found, ["ada", "ben (red and blue)"])
        self.assertEqual(missing, ["Unclaimed"])
        msgs = [note("A-01", author="Ben (Red and Blue)", to="Sand and Sea"),
                note("A-02", author="Ben (Red and Blue)", to="Sand and Sea")]
        cards = {m.tag: m for m in msgs}
        advisory = list(names.advice(self.db, cards, cards))
        self.assertEqual(len(advisory), 1)
        self.assertIn("Choose your own", advisory[0])

    def test_recovery_does_not_trust_body_mentions_duplicate_routes_or_new_mail(self):
        self.add(append(note("CHAT-01", lane="other"), "Opal"),
                 note("MAIL-01", to="Opal", lane="study"))
        self.choose("Opal")
        self.add(note("NOW-01", to="Opal", lane="other"))
        old = self.page("--recover")
        self.assertIn("MAIL-01", old)
        self.assertNotIn("NOW-01", old)
        self.assertNotIn("CHAT-01", old)
        self.page("--recover", "--ack", old.split()[-1])
        data = api.checkpoint(["study"])
        self.assertEqual([e["key"] for e in data["alerts"]], ["card:NOW-01"])

    def test_recovery_requires_explicit_preview_mode_and_valid_clock(self):
        for args in (("--recover",), ("--compact", "--after", "20261214120000"),
                     ("--compact", "--recover", "--after", "20261232120000"),
                     ("--compact", "--recover", "--plan", "related")):
            self.cli("checkpoint", "Ada", *args, error=True)


if __name__ == "__main__":
    unittest.main()
