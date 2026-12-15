"""Local coordination regressions with no edits to the live board or index."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
import io
from pathlib import Path
import sqlite3
import tempfile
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


def attachment_bytes(rows):
    body = "".join("\t".join(row) + "\n" for row in rows).encode()
    return hashlib.sha256(body).hexdigest().encode() + b"\n" + body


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

    def attachments(self, rows, *, content=None):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / verify.LOCAL_ATTACHMENTS
        path.parent.mkdir(parents=True)
        path.write_bytes(content if content is not None else attachment_bytes(rows))
        self.enterContext(patch.object(verify, "LAB", root))
        verify._ATTACHMENT_CACHE.clear()
        self.addCleanup(verify._ATTACHMENT_CACHE.clear)
        return path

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

    def test_local_attachment_matching_receipt_audit_and_trace_origin(self):
        msg = note("TESTCARD-20261214113726", author="Sage")
        history, baseline, commit = "1" * 40, "2" * 40, "3" * 40
        self.attachments([(msg.tag, msg.version, "foo/source.py", commit, history, baseline)])
        with patch.object(verify, "inventory", return_value={"foo/source.py": baseline}) as inventory:
            self.assertEqual(verify.artifacts(msg.body), {"foo/source.py": baseline})
            receipt = verify.receipt(msg, {})
            self.assertEqual(receipt["status"], "local-artifacts-match")
            self.assertEqual(receipt["artifacts"], {"foo/source.py": baseline})
            self.assertEqual(receipt["attachments"]["foo/source.py"],
                             {"source_commit": commit, "historical_git_blob": history})
            self.assertNotIn("reproduced", receipt["status"])
            inventory.assert_called_with({"foo/source.py"})
            with self.assertRaisesRegex(ValueError, "No registered control"):
                verify.receipt(replace(msg, tag="OTHER-01"), {})
            changed = replace(msg, body=msg.body + "\nEdited")
            with self.assertRaisesRegex(ValueError, "No registered control"):
                verify.receipt(changed, {})
        self.posts.clear()
        self.posts[msg.tag] = msg
        audit = self.audit_local(inventory={"foo/source.py": baseline})
        self.assertIn("artifact-pinned 1", audit)
        self.assertIn("RECHECK 0 local", audit)

    def test_local_attachment_dirty_drift_downstream_and_stale_changes(self):
        source = note("LOCAL-20261214120000", author="Sage")
        dependent = relying(note("DOWN-20261214120001", author="Ada"), source)
        baseline = "4" * 40
        self.attachments([(source.tag, source.version, "foo/local.py", "5" * 40, "6" * 40, baseline)])
        posts = {m.tag: m for m in (source, dependent)}
        with patch.object(verify, "inventory", return_value={"foo/local.py": baseline}):
            self.assertEqual(f.corrections(posts), {})
        with patch.object(verify, "inventory", return_value={}):
            changes = f.corrections(posts)
            self.assertIn(source.tag, changes)
            self.assertIn("artifact drift foo/local.py", changes[source.tag][0])
            self.assertIn(dependent.tag, changes)
            with self.assertRaisesRegex(ValueError, "Review"):
                verify.receipt(source, changes)
            with self.assertRaisesRegex(ValueError, "Local attached artifacts"):
                verify.receipt(source, {})

    def test_local_attachments_staged_drift_never_reads_local_data(self):
        msg = note("STAGE-20261214120002")
        self.attachments([(msg.tag, msg.version, "foo/staged.py", "1" * 40, "2" * 40, "3" * 40)])
        with patch.object(verify, "_local_rows", side_effect=AssertionError), \
             patch.object(verify, "inventory", return_value={}) as inventory:
            self.assertEqual(verify.artifacts(msg.body, staged=True), {})
            self.assertEqual(verify.drift({msg.tag: msg}, staged=True), {})
            self.assertEqual(f.corrections({msg.tag: msg}, staged=True), {})
            inventory.assert_called_with(set(), True)

    def test_local_attachments_never_override_inline_pins(self):
        msg = append(note("INLINE-01"), f"**Artifact** {'a' * 40} foo/inline.py")
        baseline = "b" * 40
        self.attachments([
            (msg.tag, msg.version, "foo/inline.py", "c" * 40, "a" * 40, baseline),
            (msg.tag, msg.version, "foo/extra.py", "c" * 40, "d" * 40, "e" * 40),
        ])
        self.assertEqual(verify.artifacts(msg.body), {"foo/inline.py": "a" * 40})
        with patch.object(verify, "inventory",
                          return_value={"foo/inline.py": baseline, "foo/extra.py": "e" * 40}):
            self.assertEqual(verify.drift({msg.tag: msg}), {msg.tag: ["foo/inline.py"]})
            receipt = verify.receipt(msg, {})
            self.assertEqual(receipt["status"], "artifacts-match")
            self.assertEqual(receipt["artifacts"], {"foo/inline.py": "a" * 40})
            self.assertNotIn("attachments", receipt)

    def test_local_attachments_ignore_registered_controls(self):
        msg = note("BOARD-20261214050510")
        self.attachments([(msg.tag, msg.version, "foo/control.py", "1" * 40, "2" * 40, "3" * 40)])
        self.assertEqual(verify.artifacts(msg.body), {})
        with patch.object(verify, "inventory", return_value={"foo/control.py": "3" * 40}):
            self.assertEqual(verify.drift({msg.tag: msg}), {})

    def test_local_attachment_snapshot_is_shared_and_refreshes_after_update(self):
        first = note("SNAP-20261214120003", author="Sage")
        second = note("SNAP-20261214120004", author="Ada")
        base1, base2 = "7" * 40, "8" * 40
        self.attachments([
            (first.tag, first.version, "foo/one.py", "1" * 40, "2" * 40, base1),
            (second.tag, second.version, "foo/two.py", "3" * 40, "4" * 40, base2),
        ])
        posts = {m.tag: m for m in (first, second)}
        with patch.object(verify, "inventory",
                          return_value={"foo/one.py": base1, "foo/two.py": base2}), \
             patch.object(verify, "_local_rows", wraps=verify._local_rows) as lookup:
            self.assertEqual(verify.drift(posts), {})
            self.assertEqual(lookup.call_count, 1)
        path = verify.LAB / verify.LOCAL_ATTACHMENTS
        fresh = "9" * 40
        path.write_bytes(attachment_bytes([
            (first.tag, first.version, "foo/one.py", "1" * 40, "2" * 40, base1),
            (second.tag, second.version, "foo/two.py", "3" * 40, "4" * 40, fresh),
            (second.tag, second.version, "foo/extra.py", "3" * 40, "4" * 40, base2),
        ]))
        self.assertEqual(verify.artifacts(second.body),
                         {"foo/two.py": fresh, "foo/extra.py": base2})

    def test_local_attachment_missing_bad_data_and_symlinks_fail_closed(self):
        msg = note("BADDATA-01")
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / verify.LOCAL_ATTACHMENTS
        self.enterContext(patch.object(verify, "LAB", root))
        verify._ATTACHMENT_CACHE.clear()
        self.addCleanup(verify._ATTACHMENT_CACHE.clear)
        self.assertEqual(verify.artifacts(msg.body), {})
        path.parent.mkdir(parents=True)
        row = (msg.tag, msg.version, "foo/a.py", "1" * 40, "2" * 40, "3" * 40)
        bad_row = (msg.tag, msg.version, "../secret", "1" * 40, "2" * 40, "3" * 40)
        row_bytes = ("\t".join(row) + "\n").encode()
        for content in (
            b"0" * 64 + b"\n" + row_bytes,
            attachment_bytes([row[:-1]]),
            attachment_bytes([row, row]),
            attachment_bytes([bad_row]),
        ):
            path.write_bytes(content)
            verify._ATTACHMENT_CACHE.clear()
            self.assertEqual(verify.artifacts(msg.body), {})
        inline = append(note("INLINE-02"), f"**Artifact** {'a' * 40} foo/inline.py")
        self.assertEqual(verify.artifacts(inline.body), {"foo/inline.py": "a" * 40})
        self.assertEqual(verify.receipt(inline, {})["status"], "artifacts-match")
        for parent_link in (True, False):
            case = Path(self.enterContext(tempfile.TemporaryDirectory()))
            outside = Path(self.enterContext(tempfile.TemporaryDirectory()))
            target = outside / verify.LOCAL_ATTACHMENTS
            target.parent.mkdir(parents=True)
            target.write_bytes(attachment_bytes([row]))
            if parent_link:
                (case / "_refactor").mkdir()
                (case / "_refactor/.board-local").symlink_to(target.parent, target_is_directory=True)
            else:
                local = case / "_refactor/.board-local"
                local.mkdir(parents=True)
                (local / "artifact-attachments.tsv").symlink_to(target)
            with patch.object(verify, "LAB", case):
                verify._ATTACHMENT_CACHE.clear()
                self.assertEqual(verify.artifacts(msg.body), {})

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

    def audit_local(self, *args, committed=(), inventory=None):
        with patch.object(f.board, "previous", return_value=set(committed)), \
             patch.object(verify, "inventory", return_value=inventory or {}), \
             patch.object(f, "database", side_effect=AssertionError), \
             redirect_stdout(io.StringIO()) as out:
            f.main(["audit", "--local", *args])
        return out.getvalue()

    def test_local_audit_overview_is_bounded_and_ranks_starts(self):
        self.posts.clear()
        a1 = note("A-01", author="Sage")
        a2 = relying(note("A-02", author="Ada"), a1)
        a3 = note("A-03", author="Ben", reply=a2.tag)
        b1 = note("B-01", author="Cy")
        b2 = note("B-02", author="Dee", reply=b1.tag)
        c1 = note("C-01", author="Eve")
        blob = "a" * 40
        c2 = append(relying(note("C-02", author="Fay"), c1), f"**Artifact** {blob} foo/evidence.py")
        d1 = note("D-01", author="Gus")
        self.posts.update({m.tag: m for m in (a1, a2, a3, b1, b2, c1, c2, d1)})
        out = self.audit_local(inventory={"foo/evidence.py": blob})
        self.assertIn("Advisory only. Sharing requires approval.", out)
        self.assertIn("Local cards 8", out)
        self.assertIn("local cards with local upstream links 4", out)
        self.assertIn("distinct local card pairs 4", out)
        self.assertIn("artifact-pinned 1", out)
        self.assertIn("no artifact pins 7", out)
        self.assertIn("RECHECK 0 local", out)
        starts = [line for line in out.splitlines() if line.startswith("START ")]
        self.assertEqual([line.split()[1] for line in starts], ["A-01", "B-01", "C-01"])
        self.assertIn("author sage", starts[0])
        self.assertIn("reach 2", starts[0])
        self.assertIn("reach 1", starts[1])
        self.assertIn("no alerts", starts[0])
        self.assertNotIn("D-01", out)

    def test_local_audit_focused_chain_diamond_links_and_evidence_flags(self):
        self.posts.clear()
        a = note("A-01", author="Sage")
        blob = "b" * 40
        b = append(relying(finding("B-01", author="Ada"), a), f"**Artifact** {blob} foo/b.py")
        c = relying(note("C-01", author="Ben"), a)
        d = append(relying(note("D-01", author="Cy", state="Request"), b, c), "**Requires** done:B-01")
        e = note("E-01", author="Dee", reply=d.tag)
        self.posts.update({m.tag: m for m in (a, b, c, d, e)})
        out = self.audit_local("D-01", inventory={"foo/b.py": blob})
        nodes = [line.split()[0] for line in out.splitlines() if line.split() and line.split()[0] in self.posts]
        self.assertEqual(nodes, ["D-01", "B-01", "C-01", "A-01"])
        d_line = next(line for line in out.splitlines() if line.startswith("D-01 "))
        b_line = next(line for line in out.splitlines() if line.startswith("B-01 "))
        a_line = next(line for line in out.splitlines() if line.startswith("A-01 "))
        self.assertIn("author cy", d_line)
        self.assertIn("depends:B-01", d_line)
        self.assertIn("depends:C-01", d_line)
        self.assertIn("requires:done:B-01", d_line)
        self.assertIn("Evidence field absent", d_line)
        self.assertIn("author ada", b_line)
        self.assertIn("pins:1", b_line)
        self.assertIn("Evidence field present", b_line)
        self.assertIn("links:none", a_line)
        self.assertIn("pins:0", a_line)
        self.assertNotIn("E-01", out)
        summary = self.audit_local(inventory={"foo/b.py": blob})
        self.assertIn("Local cards 5", summary)
        self.assertIn("local cards with local upstream links 4", summary)
        self.assertIn("distinct local card pairs 5", summary)
        starts = [line for line in summary.splitlines() if line.startswith("START ")]
        self.assertEqual([line.split()[1] for line in starts], ["A-01"])
        self.assertIn("reach 4", starts[0])

    def test_local_audit_stale_cycle_mentions_and_errors(self):
        self.posts.clear()
        root = note("R-01", author="Root")
        stale = relying(note("S-01", author="Stal"), root)
        self.posts.update({root.tag: append(root, "amended"), stale.tag: stale})
        out = self.audit_local("S-01")
        s_line = next(line for line in out.splitlines() if line.startswith("S-01 "))
        self.assertIn("depends:R-01(stale)", s_line)
        self.assertIn("RECHECK", s_line)

        self.posts.clear()
        x = note("X-01", author="Sage", reply="Y-01")
        y = relying(note("Y-01", author="Ada"), x)
        self.posts.update({x.tag: x, y.tag: y})
        cycle = self.audit_local("X-01")
        nodes = [line.split()[0] for line in cycle.splitlines() if line.split() and line.split()[0] in self.posts]
        self.assertEqual(nodes, ["X-01", "Y-01"])
        self.assertIn("reply:Y-01", cycle)
        self.assertIn("depends:X-01", cycle)
        self.assertIn("No local starting cards", self.audit_local())

        self.posts.clear()
        target = note("M-20261214000001", author="Root")
        mention = append(note("M-20261214000002", author="Other"), "See M-20261214000001 for context")
        self.posts.update({target.tag: target, mention.tag: mention})
        mention_out = self.audit_local("M-20261214000002")
        self.assertNotIn("M-20261214000001", mention_out)
        self.assertIn("links:none", mention_out)
        summary = self.audit_local()
        self.assertIn("local cards with local upstream links 0", summary)
        self.assertIn("distinct local card pairs 0", summary)

    def test_local_audit_summary_is_bounded(self):
        self.posts.clear()
        long_name = "author" + "x" * 100
        long_path = "foo/" + "deep/" * 20 + "evidence.py"
        card = append(note("L-01", author=long_name), f"**Artifact** {'d' * 40} {long_path}")
        self.posts.update({card.tag: card})
        out = self.audit_local(inventory={})
        lines = out.splitlines()
        self.assertLessEqual(max(len(line) for line in lines), 180)
        start = next(line for line in lines if line.startswith("START L-01 "))
        self.assertIn("RECHECK (artifact drift", start)
        self.assertIn("…", start)
        self.assertNotIn(long_path, start)
        self.assertNotIn(long_name, out)

    def test_local_audit_pins_separate_nonlocal_rejection_and_ordinary_audit(self):
        self.posts.clear()
        blob = "c" * 40
        good = append(note("G-01", author="Ada"), f"**Artifact** {blob} foo/good.py")
        bad = append(note("B-02", author="Ben"), f"**Artifact** {blob} foo/bad.py")
        committed = note("C-01", author="Cy")
        self.posts.update({m.tag: m for m in (good, bad, committed)})
        out = self.audit_local(inventory={"foo/good.py": blob}, committed={committed.body})
        self.assertIn("Local cards 2", out)
        self.assertIn("artifact-pinned 2", out)
        self.assertIn("no artifact pins 0", out)
        self.assertIn("RECHECK 1 local", out)
        self.assertIn("1 board", out)
        with patch.object(f.board, "previous", return_value={committed.body}), \
             patch.object(verify, "inventory", return_value={"foo/good.py": blob}), \
             patch.object(f, "database", side_effect=AssertionError), \
             redirect_stderr(io.StringIO()) as err:
            for tag, message in (("NOPE-01", "Unknown"), ("C-01", "not local")):
                with self.assertRaises(SystemExit):
                    f.main(["audit", "--local", tag])
                self.assertIn(message, err.getvalue())
        with patch.object(f.board, "previous", return_value=set()), \
             patch.object(verify, "inventory", return_value={}), \
             patch.object(f, "database", side_effect=AssertionError), \
             redirect_stdout(io.StringIO()) as ordinary:
            f.main(["audit"])
        self.assertIn("cards absent or changed relative to HEAD", ordinary.getvalue())


if __name__ == "__main__":
    unittest.main()
