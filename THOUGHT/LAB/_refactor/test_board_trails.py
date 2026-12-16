"""Pinned research paths and delivery behavior. Synthetic cards and SQLite only."""
from contextlib import redirect_stderr, redirect_stdout
import io
import sqlite3
import unittest
from unittest.mock import patch

if __package__:
    from . import frontier as f, board_api as api
    from .test_frontier import note, finding, relying, NOW
    from .test_board_research import append, review
else:
    import frontier as f
    import board_api as api
    from test_frontier import note, finding, relying, NOW
    from test_board_research import append, review


class TrailFixture(unittest.TestCase):
    def setUp(self):
        self.a = append(note("SRC-20261214110000", author="Ada", lane="lab"), "raretopic")
        self.b = relying(note("STEP-01", author="Ben", lane="peer"), self.a)
        self.c = relying(note("STEP-02", author="Cam", lane="peer"), self.a)
        self.d = relying(finding("LIMIT-01", author="Del", lane="remote"), self.b, self.c)
        self.e = relying(note("END-01", author="Eli"), self.d)
        self.posts = {m.tag: m for m in (self.e, self.d, self.c, self.b, self.a)}
        self.enterContext(patch.object(f, "messages", return_value=self.posts))
        self.enterContext(patch.object(f, "inventory", return_value={"lab/data"}))
        self.enterContext(patch.object(f, "graph_links", return_value={}))
        self.enterContext(patch.object(f.ops, "local_only", return_value={self.d.tag}))
        self.enterContext(patch.object(f.research, "similarities", side_effect=AssertionError("model access")))

    def cli(self, *args):
        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            f.main(list(args))
        return stdout.getvalue(), stderr.getvalue()


class FollowUps(TrailFixture):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(f, "database", side_effect=AssertionError("unexpected state access")))

    def test_diamond_collapses_routine_steps_and_keeps_boundaries(self):
        out, _ = self.cli("trail", self.a.tag)
        self.assertIn("4 current downstream", out)
        self.assertIn("+2 LOCAL Refuted LIMIT-01", out)
        self.assertIn("+3 TIP", out)
        self.assertNotIn("STEP-", out)
        self.assertNotIn("private evidence", out)
        full, _ = self.cli("trail", self.a.tag, "--all")
        self.assertIn("via STEP-01, STEP-02", full)
        self.assertEqual(full.count("+2 "), 1)
        self.assertIn("STEP-02", full)
        path, _ = self.cli("trail", self.a.tag, "--to", self.e.tag)
        self.assertEqual(len(path.splitlines()), 5)
        self.assertEqual(sum(tag in path for tag in ("STEP-01", "STEP-02")), 1)
        self.assertIn("+3", path)
        self.posts[self.e.tag] = relying(note(self.e.tag), self.d, self.a)
        shortcut, _ = self.cli("trail", self.a.tag, "--to", self.e.tag)
        self.assertEqual(len(shortcut.splitlines()), 3)

    def test_no_implicit_links_and_no_traversal_past_a_stale_version(self):
        self.posts["SAY-01"] = append(note("SAY-01", reply=self.a.tag), self.a.tag)
        self.posts["SAY-02"] = append(note("SAY-02"), self.a.tag)
        self.posts[self.b.tag] = append(self.b, "revision")
        out, _ = self.cli("trail", self.a.tag, "--all")
        self.assertNotIn("SAY-", out)
        self.assertNotIn("LIMIT-01", out)
        self.assertNotIn("END-01", out)
        self.assertIn("1 stopped", out)
        for args in [(self.a.tag, "--to", self.d.tag), (self.d.tag,), ("UNKNOWN-01",)]:
            with self.assertRaises(SystemExit):
                self.cli("trail", *args)
        self.assertNotIn("Downstream tests", self.cli("cite", self.a.tag)[1])

    def test_proactive_hints_skip_visible_results_and_keep_machine_citations_clean(self):
        expected = f"Downstream tests · 1 Refuted · board.py trail {self.a.tag}"
        for cmd in [("recall", "raretopic"), ("discover", "raretopic", "--lexical", "--related")]:
            out, _ = self.cli(*cmd)
            self.assertIn(expected, out)
            self.assertNotIn(self.d.tag, out)
        out, err = self.cli("cite", self.a.tag)
        self.assertEqual(out, f"**Depends on** {self.a.tag}@{self.a.version}\n")
        self.assertEqual(err.strip(), expected)
        _, err = self.cli("cite", self.b.tag, self.c.tag)
        self.assertIn("Peer check LIMIT-01", err)
        self.assertNotIn("Downstream tests", err)
        for cmd in [("recall", "--lane", "peer", "--related"), ("discover", "test", "--lexical", "--all")]:
            self.assertNotIn("Downstream tests", self.cli(*cmd)[0])

    def test_verification_is_visible_even_if_later_work_continues(self):
        report = review(self.a)
        self.posts[report.tag] = report
        self.posts["MORE-01"] = relying(note("MORE-01"), report)
        self.assertIn("Reproduced CHECK-01", self.cli("trail", self.a.tag)[0])
        self.assertIn("1 Reproduced", self.cli("recall", "raretopic")[0])
        self.assertNotIn("1 Reproduced", self.cli("recall", "raretopic", "--related")[0])

    def test_superseded_and_unpinned_results_never_appear_as_current(self):
        self.posts["FIX-01"] = note("FIX-01", "Superseded", reply=self.b.tag)
        self.posts["CHAT-01"] = finding("CHAT-01", reply=self.a.tag)
        out, _ = self.cli("trail", self.a.tag)
        self.assertIn("1 current downstream", out)
        self.assertNotIn("CHAT-01", out)
        self.assertNotIn("LIMIT-01", out)
        self.assertIn("board.py impact", out)
        self.assertIn("board.py related", self.cli("trail", "CHAT-01")[0])


class CitationDelivery(TrailFixture):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(api.board, "markdown_mode", return_value=False))
        uri = f"file:trails-{id(self)}?mode=memory&cache=shared"
        self.db = sqlite3.connect(uri, uri=True)
        self.addCleanup(self.db.close)
        self.db.executescript(f.SCHEMA + "INSERT INTO reader_bindings VALUES('worker-1','ada');")
        self.enterContext(patch.object(f, "database", lambda preview: sqlite3.connect(uri, uri=True)))
        self.enterContext(patch.object(f.identity, "resident", return_value={
            "agent_id": "worker-1", "identity_status": "registered"}))

    def test_cross_lane_citations_use_one_shared_receipt(self):
        self.posts["SAY-01"] = append(note("SAY-01"), self.a.tag)
        self.posts["MINE-01"] = relying(note("MINE-01", author="Ada"), self.a)
        self.posts["ASK-01"] = relying(note("ASK-01", state="Request"), self.a)
        page = api.checkpoint(["elsewhere"])
        self.assertEqual({row["key"] for row in page["alerts"]}, {"card:STEP-01", "card:STEP-02"})
        for row in page["alerts"]:
            self.assertIn("CITATION", row["text"])
            self.assertIn("cites " + self.a.tag, row["text"])
        self.assertEqual(api.checkpoint(["elsewhere"], ack=page["receipt"])["recorded"], 2)
        out, _ = self.cli("checkpoint", "Ada", "--lane", "peer", "--preview")
        self.assertEqual(out, "No updates.\n")
        self.posts[self.a.tag] = append(self.a, "revision")
        changed = api.checkpoint(["elsewhere"])
        self.assertEqual({row["key"] for row in changed["alerts"]},
                         {"review:MINE-01", "review:STEP-01", "review:STEP-02"})
        self.assertTrue(all(row["text"].startswith("RECHECK") for row in changed["alerts"]))
        api.checkpoint(["elsewhere"], ack=changed["receipt"])
        self.assertEqual(api.checkpoint(["elsewhere"])["alerts"], [])

    def test_only_current_direct_file_pins_extend_routes(self):
        with self.db:
            self.db.execute("INSERT INTO pins VALUES(?,?,?,?,?)",
                            ("ada", self.b.tag, "lab/data", self.b.version, "a"*64))
        with patch.object(f, "digest", return_value="a"*64):
            alerts = api.checkpoint(["elsewhere"])["alerts"]
            self.assertEqual(sum("LIMIT-01" in a["key"] for a in alerts), 1)
            self.assertNotIn("END-01", str(alerts))
            self.assertNotIn("lab/data", str(alerts))
            others = list(f.events(self.db, "ivy", [], NOW))
            self.assertFalse(any(e.key == "card:LIMIT-01" for e in others))
        with patch.object(f, "digest", return_value="b"*64):
            stale = api.checkpoint(["elsewhere"])["alerts"]
            self.assertTrue(any(e["text"].startswith("RECHECK") for e in stale))
            self.assertFalse(any(e["key"] == "card:LIMIT-01" for e in stale))

    def test_review_route_requires_the_delivered_version_and_can_recur(self):
        page = api.checkpoint(["elsewhere"])
        api.checkpoint(["elsewhere"], ack=page["receipt"])
        self.posts[self.b.tag] = append(self.b, "never delivered")
        for _ in range(2):
            self.posts[self.a.tag] = append(self.a, "source edited")
            page = api.checkpoint(["elsewhere"])
            self.assertEqual([a["key"] for a in page["alerts"]], ["review:STEP-02"])
            api.checkpoint(["elsewhere"], ack=page["receipt"])
            self.posts[self.a.tag] = self.a
            self.posts[self.b.tag] = self.b
            restored = api.checkpoint(["elsewhere"])
            self.assertEqual(restored["alerts"], [])
            api.checkpoint(["elsewhere"], ack=restored["receipt"])
            self.posts[self.b.tag] = append(self.b, "never delivered")

    def test_plan_hints_without_consuming_any_versions(self):
        with patch.object(f.research, "similarities", side_effect=ValueError("offline")):
            out, _ = self.cli("checkpoint", "Ada", "--lane", "elsewhere", "--plan", "raretopic", "--preview")
        self.assertIn("Downstream tests · 1 Refuted", out)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM delivered").fetchone(), (0,))


if __name__ == "__main__":
    unittest.main()
