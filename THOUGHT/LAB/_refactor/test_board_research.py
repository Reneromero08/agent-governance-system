"""Synthetic cards and isolated reader state. No live tasks, network or model."""
from contextlib import redirect_stdout
from dataclasses import replace
import io
import sqlite3
import unittest
from unittest.mock import patch

if __package__:
    from . import frontier as f, board_research as r
    from .test_frontier import note, relying, NOW
else:
    import frontier as f, board_research as r
    from test_frontier import note, relying, NOW


def append(msg, body):
    return replace(msg, body=msg.body + "\n" + body)


def review(source, verdict="Reproduced", who="Bob", tag="CHECK-01"):
    msg = relying(note(tag, author=who, reply=source.tag, lane="peer"), source)
    return append(msg, f"**Verification** {verdict}\n**Evidence:** Matched controls\n**Limits:** Synthetic")


def request(tag, mode, source):
    msg = relying(note(tag, state="Request", author="Ben", to="Ada"), source)
    return append(msg, f"**Requires** {mode}:{source.tag}")


class BoardResearch(unittest.TestCase):
    def setUp(self):
        self.source = note("RESULT-01", author="Sage", lane="remote")
        self.task = request("ASK-01", "verified", self.source)
        self.posts = {m.tag: m for m in (self.source, self.task)}
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(f.SCHEMA)
        self.enterContext(patch.object(f, "messages", return_value=self.posts))
        self.enterContext(patch.object(f, "inventory", return_value=set()))
        self.enterContext(patch.object(f, "graph_links", return_value={}))

    def capture(self, *args):
        with redirect_stdout(io.StringIO()) as out:
            f.main(list(args))
        return out.getvalue()

    def checkpoint(self, preview=False):
        with self.db, redirect_stdout(io.StringIO()) as out:
            candidates = list(f.events(self.db, "ada", ["study"], NOW))
            f.deliver(self.db, "ada", candidates, preview, None)
        return out.getvalue()

    def test_cli_require_and_validation(self):
        lines = self.capture("require", "verified:RESULT-01")
        self.assertIn("**Depends on** RESULT-01@" + self.source.version, lines)
        self.assertIn("**Requires** verified:RESULT-01", lines)
        for msg in (self.task, review(self.source)):
            f.board.card(msg.tag + ".md", msg.body)
        for msg in (append(self.task, "**Requires** verified:RESULT-01"),
                    append(note("FAIL-01"), "**Effect** Recovered"),
                    append(note("FAIL-02"), "**Requires** done:ASK-01"),
                    review(self.source, "Agreed")):
            with self.assertRaises(ValueError):
                f.board.card(msg.tag + ".md", msg.body)
        with patch.object(f.board.subprocess, "check_output", return_value=b"remote/peer/study/file\x00"):
            errors = f.board.check_routes(self.source.body + "\n" + review(self.source, who="SAGE (lab)").body)
            self.assertTrue(any("different named author" in e for e in errors))

    def test_reproduction_and_dispute_change_readiness_once(self):
        self.assertIn("WAIT verified:RESULT-01", self.checkpoint())
        self.assertEqual(self.checkpoint(), "No updates.\n")
        self.posts["CHECK-01"] = review(self.source, who="Sage")
        self.assertNotIn("READY", self.checkpoint())
        self.posts["CHECK-01"] = review(self.source, "Inconclusive")
        self.assertNotIn("READY", self.checkpoint())
        self.posts["CHECK-01"] = review(self.source)
        self.assertIn("READY ASK-01", self.checkpoint())
        self.assertIn("READY ASK-01", self.capture("tasks"))
        self.assertEqual(self.checkpoint(), "No updates.\n")
        self.posts["OTHER-01"] = review(self.source, "Contradicted", "Zed", "OTHER-01")
        self.assertIn("Disputed", self.capture("reviews", "RESULT-01"))
        self.assertIn("RECHECK ASK-01", self.checkpoint())
        self.assertNotIn("READY", self.capture("tasks"))
        self.posts["FIX-01"] = note("FIX-01", "Superseded", reply="OTHER-01", lane="peer")
        self.assertIn("READY ASK-01", self.checkpoint())
        self.posts["RESULT-01"] = append(self.source, "edited source")
        self.assertIn("RECHECK ASK-01", self.checkpoint())
        self.assertIn("Unverified", self.capture("reviews", "RESULT-01"))

    def test_done_requires_evidence_and_correct_recipient_through_acceptance(self):
        a = note("BASE-01", "Request", author="Sage", to="Ben", lane="elsewhere")
        self.posts[a.tag] = a
        self.posts["NEXT-01"] = request("NEXT-01", "done", a)
        def ready():
            return "READY NEXT-01" in self.capture("tasks", "--lane", "study")
        done = note("DONE-01", "Done", author="Ben", reply=a.tag)
        self.posts[done.tag] = done
        self.assertFalse(ready())
        self.posts[done.tag] = append(note(done.tag, "Done", author="Eve", reply=a.tag), "**Evidence:** OK")
        self.assertFalse(ready())
        self.posts["YES-01"] = note("YES-01", "Accepted", author="Ben", reply=a.tag)
        self.assertFalse(ready())
        self.posts[done.tag] = append(note(done.tag, "Done", author="Ben", reply="YES-01"), "**Evidence:** OK")
        self.assertTrue(ready())
        self.posts["FIX-01"] = note("FIX-01", "Superseded", reply=done.tag)
        self.assertFalse(ready())

    def test_nested_work_cannot_skip_an_unmet_gate(self):
        self.posts["NEXT-01"] = request("NEXT-01", "done", self.task)
        self.posts["DONE-01"] = append(note("DONE-01", "Done", author="Ada", reply=self.task.tag),
                                       "**Evidence:** premature")
        self.assertNotIn("READY NEXT-01", self.capture("tasks"))
        self.assertIn("WAIT verified:RESULT-01", self.capture("tasks"))

    def test_metrics_count_committed_output_and_current_effects_only(self):
        self.checkpoint(preview=True)
        with redirect_stdout(io.StringIO()) as stream, patch.object(
                stream, "flush", side_effect=BrokenPipeError), self.assertRaises(BrokenPipeError):
            with self.db:
                f.deliver(self.db, "ada", [], False, None)
        self.assertIsNone(self.db.execute("SELECT * FROM checkpoint_totals").fetchone())
        output = self.checkpoint() + self.checkpoint()
        self.assertEqual(self.db.execute("SELECT * FROM checkpoint_totals").fetchone(),
                         (1, 2, 1, 1, len(output.encode())))
        msg = append(review(self.source), "**Effect** Transferred")
        self.posts[msg.tag] = msg
        def stats():
            with redirect_stdout(io.StringIO()) as out:
                r.metrics(self.db, self.posts, f.corrections(self.posts), [], {})
            return out.getvalue()
        self.assertIn("Transferred 1", stats())
        self.posts[self.source.tag] = append(self.source, "drift")
        self.assertIn("Transferred 0", stats())

    def test_discovery_scope_rank_and_read_only(self):
        with patch.object(f, "database", side_effect=AssertionError), patch.object(
                r, "similarities", return_value=[[0.85, 0.14]]) as rank:
            brief = self.capture("discover", "other wording")
            self.assertIn("0.850", brief)
            self.assertIn("--all", brief)
            self.assertNotIn("0.140", brief)
            self.assertIn("0.140", self.capture("discover", "other wording", "--all"))
            rank.return_value = [[0.15]]
            self.capture("discover", "other wording", "--lane", "study")
            self.assertEqual(rank.call_args.args[1], [self.task])

    def test_no_stale_ranking_after_correction_during_inference(self):
        opts = type("Options", (), {"lane": [], "queries": ["example"]})
        with patch.object(r, "similarities", return_value=[[0.8, 0.1]]):
            with self.assertRaisesRegex(ValueError, "Board changed"):
                r.discover(self.posts, opts, {}, f.summary, lambda: {})


if __name__ == "__main__":
    unittest.main()
