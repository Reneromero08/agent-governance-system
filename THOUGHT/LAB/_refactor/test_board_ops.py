"""Local coordination regressions with no edits to the live board or index."""
from contextlib import redirect_stdout
from dataclasses import replace
import io
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import board_ops as ops, board_verify as verify, frontier as f
    from .test_frontier import note, finding, relying, NOW
    from .test_board_research import append
else:
    import board_ops as ops, board_verify as verify, frontier as f
    from test_frontier import note, finding, relying, NOW
    from test_board_research import append


class Operations(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(f.SCHEMA)
        self.ask = note("ASK-01", "Request", author="Sage", to="Ada and Ben")
        self.posts = {self.ask.tag: self.ask}
        self.enterContext(patch.object(f, "messages", return_value=self.posts))
        self.enterContext(patch.object(f, "inventory", return_value=set()))
        self.enterContext(patch.object(f, "graph_links", return_value={}))

    def grab(self, reader="ada", action="take", now=NOW, number=1, waiting=None, changes=None):
        args = SimpleNamespace(reader=reader, action=action, minutes=1, tag=self.ask.tag, id=number)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            return ops.reserve(self.db, args, now, self.posts, set(f.outstanding(self.posts)),
                               changes or {}, waiting or {}, f.addressed)

    def read(self, now):
        with self.db, redirect_stdout(io.StringIO()) as output:
            f.deliver(self.db, "ben", list(f.events(self.db, "ben", ["study"], now)), False, None)
        return output.getvalue()

    def test_reserve_extend_expiry_fencing_and_release(self):
        self.grab()
        self.assertIn("HELD #1 ada", self.read(NOW))
        self.assertEqual(self.read(NOW), "No updates.\n")
        for user, action in (("ben", "take"), ("ben", "drop"), ("ben", "extend")):
            with self.assertRaises(ValueError):
                self.grab(user, action)
        self.grab(action="extend", now=NOW+30)
        self.assertEqual(self.read(NOW+70), "No updates.\n")
        self.assertIn("AVAILABLE after #1", self.read(NOW+90))
        self.assertIn("#2", self.grab("ben", now=NOW+91))
        with self.assertRaises(ValueError):
            self.grab(action="drop", now=NOW+92)
        self.grab("ben", "drop", now=NOW+92, number=2)
        self.assertIn("#3", self.grab(now=NOW+93))

    def test_unready_foreign_closed_and_changed_requests(self):
        with self.assertRaises(ValueError):
            self.grab("ann")
        with self.assertRaises(ValueError):
            self.grab(waiting={"ASK-01": ["done:X-01"]})
        with self.assertRaises(ValueError):
            self.grab(changes={"ASK-01": ["drift"]})
        self.grab()
        self.posts["ASK-01"] = append(self.ask, "amended request")
        with self.assertRaises(ValueError):
            self.grab(action="extend")
        self.posts["FIN-01"] = note("FIN-01", "Done", author="Ben", reply="ASK-01")
        self.assertIn("ASK-01", list(f.outstanding(self.posts)))
        self.posts["FIN-01"] = append(self.posts["FIN-01"], "**Evidence:** Verified output")
        with self.assertRaises(ValueError):
            self.grab("ben")

    def test_open_request_and_disposition(self):
        self.posts["ASK-01"] = note("ASK-01", "Request", to="Open")
        self.grab("zoe")
        self.posts["ACK-01"] = note("ACK-01", "Accepted", author="Zoe", reply="ASK-01")
        self.assertNotIn("ASK-01", list(f.outstanding(self.posts)))
        with redirect_stdout(io.StringIO()) as out:
            ops.decisions(self.posts, "ASK-01", f.addressed)
        self.assertIn("Accepted ACK-01 by zoe", out.getvalue())

    def test_index_overlap_including_renames_and_expiry(self):
        self.db.execute("INSERT INTO leases VALUES(1,'ada','foo/bar',?)", (NOW+10,))
        paths = {"foo/bar/test", "foo/bar2", "foo/baz"}
        def warnings(reader, now):
            return list(ops.overlaps(self.db, now, paths, reader, f.overlap))
        self.assertEqual(len(warnings("", NOW)), 1)
        self.assertEqual(warnings("ada", NOW), [])
        self.assertEqual(warnings("ben", NOW+10), [])
        with patch.object(ops, "staged_paths", return_value=paths), redirect_stdout(io.StringIO()) as out:
            ops.preflight(self.db, NOW, "ben", f.overlap, f.corrections)
        self.assertIn("overlaps foo/bar/test", out.getvalue())

    def test_opposing_outcomes_and_different_conditions(self):
        a = finding("A-01")
        b = finding("B-01")
        b = replace(b, body=b.body.replace("Refuted", "Supported"), title=a.title.replace("A-01 ·", "B-01 ·"))
        c = relying(note("C-01"), a)
        posts = {m.tag: m for m in (a,b,c)}
        self.assertEqual(set(f.corrections(posts)), set(posts))
        posts[b.tag] = replace(b, body=b.body.replace("Orthogonal", "Other"))
        self.assertEqual(f.corrections(posts), {})

    def test_artifact_freshness_and_receipt_no_card_code(self):
        msg = append(self.ask, "**Artifact** " + "a"*40 + " foo/a b.py")
        dependent = relying(note("DOWN-01"), msg)
        posts = {m.tag: m for m in (msg, dependent)}
        for path in ("../secret", "/root/x", ".hidden", "a/../../name"):
            with self.assertRaises(ValueError):
                verify.artifacts("**Artifact** " + "a"*40 + " " + path)
        with patch.object(verify, "inventory", return_value={}):
            changes = f.corrections(posts)
            self.assertIn("DOWN-01", changes)
            with self.assertRaises(ValueError):
                verify.receipt(msg, changes)
        with patch.object(verify.subprocess, "run", side_effect=AssertionError):
            self.assertEqual(verify.receipt(msg, {})["status"], "artifacts-match")
            with self.assertRaises(ValueError):
                verify.receipt(replace(msg, tag="BOARD-20261214050510"), {})

    def test_unstaged_artifact_edits_are_lab_relative_and_index_stays_independent(self):
        path, blob = "foo/shared result.py", "a" * 40
        msg = append(self.ask, f"**Artifact** {blob} {path}")
        consumer = relying(note("NEXT-02"), msg)
        posts = {m.tag: m for m in (msg, consumer)}

        def git(argv, cwd):
            self.assertEqual(cwd, verify.LAB)
            self.assertEqual(argv[-2:], ["--", path])
            if "diff-files" in argv:
                prefix = "" if "--relative" in argv else "THOUGHT/LAB/"
                return (prefix + path + "\0").encode()
            self.assertIn("ls-files", argv)
            return f"100644 {blob} 0\t{path}\0".encode()

        with patch.object(verify.subprocess, "check_output", side_effect=git):
            self.assertEqual(set(f.corrections(posts)), set(posts))
            with self.assertRaisesRegex(ValueError, "dirty"):
                verify.artifact_lines([path])
            self.assertEqual(f.corrections(posts, staged=True), {})

    def test_baselines_required_and_latency(self):
        msg = append(relying(finding(), self.ask), "**Effect** Transferred\n**Saved seconds** 10")
        with self.assertRaises(ValueError):
            f.board.card(msg.tag + ".md", msg.body)
        f.board.card(msg.tag + ".md", msg.body + "\n**Baseline** matched timing A/B")
        report = append(note("B-20261214003000"), "**Verification** Reproduced")
        self.assertEqual(list(f.research.reproduction_seconds({"A-20261214001000": [report]})), [1200])

    def test_handoff_guidance_and_versions(self):
        msg = finding(reply="ASK-01")
        self.assertIn("CITATION", next(ops.guidance({msg.tag: msg}, {msg.tag}, {})))
        with patch.object(f.board, "previous", return_value={msg.body}):
            self.assertEqual(ops.local_only({msg.tag: msg, self.ask.tag: self.ask}), {"ASK-01"})


if __name__ == "__main__":
    unittest.main()
