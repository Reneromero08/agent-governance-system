"""Recovery, reader continuity and peer evidence. No live state or model writes."""
from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
import io
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import board, board_identity as identity, board_ops as ops, board_research as research, frontier as f
    from .test_frontier import finding, note, relying, NOW
    from .test_board_research import append, request, review
else:
    import board
    import board_identity as identity
    import board_ops as ops
    import board_research as research
    import frontier as f
    from test_frontier import finding, note, relying, NOW
    from test_board_research import append, request, review


def cards(*items):
    return {m.tag: m for m in items}


class Checkpoints(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(f.SCHEMA)
        self.tracked = self.enterContext(patch.object(f, "inventory", return_value=set()))
        self.enterContext(patch.object(f, "graph_links", return_value={}))

    def deliver(self, reader="ada", lanes=("study",), preview=False):
        with self.db, redirect_stdout(io.StringIO()) as output:
            items = list(f.events(self.db, reader, list(lanes), NOW))
            f.deliver(self.db, reader, items, preview, None, True)
        return output.getvalue()

    def test_live_draft_does_not_block_unrelated_delivery_or_pass_the_index(self):
        good = note("OK-01")
        parent = note("BAD-02", "Request", to="Ada")
        child = note("REPLY-03", "Accepted", author="Ada", reply=parent.tag)
        follow = request("NEXT-04", "done", child)
        files = {board.CARDS / (m.tag + ".md"): m.body for m in (good, parent, child, follow)}
        bad = board.CARDS / "BAD-02.md"
        files[bad] = note(parent.tag, "Open").body
        with patch.object(Path, "glob", return_value=list(files)), patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "read_text", autospec=True, side_effect=lambda p, **kw: files.get(p, "# Lab")), \
                patch.object(ops, "local_only", return_value=set()), redirect_stderr(io.StringIO()) as warnings:
            out = self.deliver()
            self.assertIn(good.tag, out)
            self.assertNotIn(child.tag, out)
            self.assertNotIn("READY", out)
            self.assertIn("BAD-02.md", warnings.getvalue())
            self.assertIn("REPLY-03", warnings.getvalue())
            self.assertEqual(self.deliver(), "No updates.\n")
            with self.assertRaisesRegex(ValueError, "State"):
                board.read(strict=True)
            index = b"100644 a 0\tHORMIGUA_MESSAGE_BOARD.md\0" b"100644 b 0\t_refactor/handoffs/BAD-02.md\0"
            with patch.object(board.subprocess, "check_output", return_value=index), \
                    patch.object(board, "blobs", return_value=["# Lab", files[bad]]):
                with self.assertRaisesRegex(ValueError, "State"):
                    board.staged_board()
            files[bad] = parent.body
            self.assertEqual(board.read(strict=True), board.read())
            self.assertEqual(set(f.messages()), set(cards(good, parent, child, follow)))
            after = self.deliver()
            self.assertNotIn(good.tag, after)
            self.assertIn("WAIT done:REPLY-03", after)
            self.assertEqual(self.deliver(), "No updates.\n")

    def test_separate_cycle_checks_and_mixed_downstream_branches(self):
        safe = note("SAFE-01")
        a, b = note("A-02", reply="B-03"), note("B-03", reply="A-02")
        c, d = note("C-04"), note("D-05")
        e = relying(note("E-06"), a)
        g = note("G-07", reply=c.tag)
        # A parent citing its reply is valid. Neither individual graph contains a loop.
        reply = note("MORE-08", reply=safe.tag)
        text = board.merge("# Lab", [m.body for m in (relying(safe, reply), reply, a, b, relying(c, d),
                                                      relying(d, c), e, g, note("LOST-09", reply="NO-10"))])
        with redirect_stderr(io.StringIO()) as warnings:
            filtered = board.isolate(text + "\n## 2026-12-14 | Broken\n")
        self.assertEqual([e[0] for e in board.posts(filtered)], [safe.tag, reply.tag])
        for reason in ("circular reply", "circular evidence", "missing NO-10", "unnamed"):
            self.assertIn(reason, warnings.getvalue())
        self.assertTrue(list(board.check_threads(text)))

    def test_qualified_lanes_preserve_bare_audiences_and_isolate_siblings(self):
        first, other = "wall_1/moonshot_core", "wall_2/moonshot_core"
        self.tracked.return_value = {first + "/a", other + "/b", "shared/x"}
        one = note("ONE-01", lane=first)
        two = note("TWO-02", lane=other)
        broad = note("BOTH-03", lane="moonshot_core")
        mixed = note("MIX-04", lane=first + "` · `shared")
        self.assertEqual(f.origin(mixed), first)
        self.assertEqual(mixed.lanes, {first, "shared"})
        board.card("ONE-01.md", one.body)
        with patch.object(board.subprocess, "check_output", return_value="\0".join(self.tracked.return_value).encode()):
            self.assertFalse(board.check_routes(one.body + "\n" + mixed.body))
            for invalid in ("wall_1/moonshot", "wall_3/moonshot_core", "../wall_1/moonshot_core"):
                self.assertTrue(board.check_routes(mixed.body.replace(first, invalid)))
        with patch.object(f, "messages", return_value=cards(one, two, broad, mixed)):
            exact = self.deliver(lanes=[first], preview=True)
            self.assertIn(one.tag, exact)
            self.assertIn(mixed.tag, exact)
            self.assertNotIn(two.tag, exact)
            self.assertNotIn(broad.tag, exact)
            self.assertIn(broad.tag, self.deliver(lanes=["moonshot_core"], preview=True))
            self.db.execute("INSERT INTO subscriptions VALUES(?,?)", ("ada", first))
            saved = self.deliver(lanes=[], preview=True)
            self.assertIn(broad.tag, saved)
            self.assertIn(one.tag, saved)
            self.assertNotIn(two.tag, saved)

    def test_same_display_name_different_readers_rename_and_revised_evidence(self):
        a = dict(agent_id="worker-A", display_name="Same", identity_status="registered")
        b = dict(a, agent_id="worker-B")
        msg = note("NEW-01")
        posts = cards(msg)
        with patch.object(f, "messages", return_value=posts), redirect_stderr(io.StringIO()):
            self.assertIn(msg.tag, self.deliver("ada"))
            with self.db:
                self.db.execute("INSERT INTO leases VALUES(1,'ada','shared',?)", (NOW + 60,))
                self.db.execute("INSERT INTO pins VALUES('ada','NEW-01','shared',?,?)", (msg.version, "sha"))
            with self.db:
                self.assertEqual(identity.configure(self.db, "ada", a, bind="worker-A"), "ada")
            for name, profile, key in (("ada", b, "worker-B"), ("new", a, "worker-A"),
                                       ("new", b, "worker-A"), ("ben (lane)", b, "worker-B")):
                with self.assertRaises(ValueError), self.db:
                    identity.configure(self.db, name, profile, bind=key)
            with patch.dict(os.environ, AGS_AGENT_ID="worker-B"):
                with self.assertRaises(ValueError):
                    identity.resolve(self.db, "ada", b)
                with self.assertRaises(ValueError):
                    identity.resolve(self.db, "ada", dict(agent_id=None, identity_status="unavailable"))
            with self.db:
                identity.configure(self.db, "ben", b, bind="worker-B")
            renamed = identity.resolve(self.db, "same", dict(a, session_id="fresh"))
            other = identity.resolve(self.db, "same", b)
            self.assertEqual((renamed, other), ("ada", "ben"))
            self.assertIn("RECHECK", self.deliver(renamed))
            self.assertEqual(self.deliver(renamed), "No updates.\n")
            self.assertIn("REPLAYED NEW-01", self.deliver(other))
            self.assertFalse(self.db.execute("SELECT 1 FROM pins WHERE reader='ben'").fetchone())
            self.assertEqual(self.db.execute("SELECT owner FROM leases").fetchall(), [("ada",)])
            posts[msg.tag] = append(msg, "new controls")
            for reader in (renamed, other):
                self.assertIn("REPLAYED NEW-01", self.deliver(reader))
            with self.db:
                identity.configure(self.db, "ada", a, unbind="worker-A")
            self.assertEqual(identity.resolve(self.db, "same", a), "same")
            self.assertEqual(self.deliver("ada"), "No updates.\n")

    def test_preview_overlap_and_fallback_do_not_merge_or_record_delivery(self):
        with closing(sqlite3.connect(":memory:")) as legacy:
            self.assertEqual(identity.bindings(legacy), {})
        self.db.execute("INSERT INTO delivered VALUES('ada research','card:X-01','v1')")
        self.db.commit()
        items = [f.Event(1, "card:X-01", "v1", "private"), f.Event(1, "card:X-02", "v2", "other")]
        before = self.db.total_changes
        self.assertEqual(identity.comparison(self.db, "ada", items), (2, [("ada research", 1)]))
        with redirect_stderr(io.StringIO()) as warnings:
            identity.first_use(self.db, "ada", items)
            profile = dict(agent_id=None, identity_status="unavailable")
            self.assertEqual(identity.resolve(self.db, "ada", profile), "ada")
            with self.assertRaises(ValueError):
                identity.configure(self.db, "ada", profile, bind="worker-A")
        self.assertIn("2 unseen versions", warnings.getvalue())
        self.assertNotIn("private", warnings.getvalue())
        self.assertIn("Using named reader ada", warnings.getvalue())
        self.assertEqual(self.db.total_changes, before)

    def test_bound_author_cannot_add_a_verification_as_a_renamed_reader(self):
        source = note("CLAIM-01", author="Ada")
        report = review(source, who="Renamed")
        staged = source.body + "\n" + report.body
        uri = f"file:bound{id(self)}?mode=memory&cache=shared"
        db = sqlite3.connect(uri, uri=True)
        self.addCleanup(db.close)
        db.executescript(f.SCHEMA)
        with db:
            db.execute("INSERT INTO reader_bindings VALUES('agent','ada')")
        with patch.object(f, "database", lambda preview: sqlite3.connect(uri, uri=True)), \
                patch.object(identity, "resident", return_value={"agent_id": "agent"}), \
                patch.object(ops, "staged_paths", return_value={"_refactor/handoffs/CHECK-01.md"}) as paths:
            self.assertIn("bound From name ada", next(f.bound_review_errors(staged)))
            paths.return_value = {"_refactor/handoffs/UNRELATED-02.md"}
            self.assertEqual(list(f.bound_review_errors(staged)), [])


class Evidence(unittest.TestCase):
    def test_mentions_are_only_leads_and_current_peer_checks_keep_cite_machine_readable(self):
        source = note("SAGE-20261214110000")
        peer = relying(finding("PEER-20261214120000", reply=source.tag, author="Ben"), source)
        repair = append(note("FIX-20261214130000"), "Compared with " + peer.tag)
        posts = cards(source, peer, repair)
        self.assertEqual(f.corrections(posts), {})
        self.assertEqual(list(research.connections(posts)), [(peer.tag, source.tag, "reply+pinned"),
                                                             (repair.tag, peer.tag, "mention")])
        rows = "\n".join(research.related(posts, {peer.tag}, {}, {source.tag}))
        self.assertIn(f"-> reply+pinned {source.tag} LOCAL", rows)
        self.assertIn(f"<- mention {repair.tag}", rows)
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as hint:
            f.cite(posts, [source.tag])
        self.assertEqual(out.getvalue(), f"**Depends on** {source.tag}@{source.version}\n")
        self.assertIn(peer.tag, hint.getvalue())
        self.assertIn("MENTION", "\n".join(ops.guidance(cards(repair), [repair.tag], {})))
        self.assertNotIn("MENTION", "\n".join(ops.guidance(posts, [repair.tag], {})))
        posts[source.tag] = append(source, "updated")
        self.assertEqual(set(f.corrections(posts)), {peer.tag})
        self.assertIn("reply+stale pin", next(research.related(posts, {source.tag}, f.corrections(posts), set())))

    def test_newline_mismatch_still_requires_review_and_real_drift_still_blocks(self):
        source = note("WALL-01")
        child = relying(note("CHECK-02"), source)
        for ending in ("\n", "\r\n"):
            digest = hashlib.sha256((source.body + ending).encode()).hexdigest()
            pasted = replace(child, body=child.body.replace(source.version, digest))
            posts = cards(source, pasted)
            self.assertIn("trailing newline", f.corrections(posts)[child.tag][0])
            with self.assertRaisesRegex(ValueError, "Review"):
                f.cite(posts, [child.tag])
        self.assertEqual(f.corrections(cards(source, child)), {})
        changes = f.corrections(cards(append(source, "changed"), child))
        self.assertIn("changed WALL-01@", changes[child.tag][0])

    def test_owner_only_completion_requires_evidence_and_retains_original_receipts(self):
        parent = note("P-01", "Request", author="Sage", to="Ada")
        task = note("ACCEPT-02", "Accepted", author="Ada", reply=parent.tag)
        sibling = append(note("DONE-03", "Done", author="Ada", reply=parent.tag), "**Evidence:** Saved controls")
        follow = request("NEXT-04", "done", task)
        posts = cards(parent, task, sibling, follow)
        originals = ops.footprint(posts)
        self.assertIn(task.tag, set(f.outstanding(posts)))
        self.assertEqual(research.gates(posts, {}, f.addressed)[follow.tag], ["done:ACCEPT-02"])
        with self.assertRaises(ValueError):
            f.closure(posts, "ben", task.tag, sibling.tag)
        with redirect_stdout(io.StringIO()) as out:
            f.closure(posts, "ada", task.tag, sibling.tag)
        self.assertEqual(ops.footprint(posts), originals)
        envelope = "## 2026-12-14 | CONFIRM-05 · Confirm\n**For** `study`\n**To** Sage\n"
        body = board.card("CONFIRM-05.md", envelope + out.getvalue())
        done = board.Message(*next(board.posts(body)))
        self.assertEqual(board.dependencies(done.tag, body), {task.tag: task.version, sibling.tag: sibling.version})
        posts[done.tag] = done
        self.assertNotIn(task.tag, set(f.outstanding(posts)))
        self.assertEqual(research.gates(posts, {}, f.addressed)[follow.tag], [])
        posts[sibling.tag] = append(sibling, "changed")
        changes = f.corrections(posts)
        self.assertIn(task.tag, set(f.outstanding(posts, changes=changes)))
        self.assertEqual(research.gates(posts, changes, f.addressed)[follow.tag], ["done:ACCEPT-02"])

    def test_request_list_and_prerequisites_agree_on_owner_evidence_and_disputes(self):
        parent = note("ASK-01", "Request", author="Ben", to="Ada")
        follow = request("NEXT-02", "done", parent)
        for author, evidence, disputed, closed in (("Ada", False, False, False), ("Cara", True, False, False),
                                                  ("Ada", True, True, False), ("Ada", True, False, True)):
            with self.subTest(author=author, evidence=evidence, disputed=disputed):
                done = note("DONE-03", "Done", author=author, reply=parent.tag)
                if evidence:
                    done = append(done, "**Evidence:** Valid controls")
                posts = cards(parent, follow, done)
                if disputed:
                    posts["CHECK-01"] = review(done, verdict="Contradicted")
                changes = f.corrections(posts)
                waiting = research.gates(posts, changes, f.addressed)
                pending = set(f.outstanding(posts, waiting, changes))
                self.assertEqual(parent.tag not in pending, closed)
                self.assertEqual(not waiting[follow.tag], closed)
                with redirect_stdout(io.StringIO()) as out:
                    ops.decisions(posts, parent.tag, f.addressed, changes, waiting)
                self.assertEqual("Done DONE-03" in out.getvalue(), closed)

    def test_discover_keeps_semantic_leads_and_adds_rare_word_hits_without_model_dependency(self):
        original = note("LEAD-01")
        rare = append(note("TEST-02"), "Rareword detector")
        posts = cards(original, rare, note("OTHER-03"))
        args = SimpleNamespace(queries=["Rareword"], lane=[], lexical=False, all=False)
        with patch.object(research, "similarities", return_value=[[0.95, 0.1, 0.05]]) as model, \
                redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(research.discover(posts, args, {}, f.summary, lambda: posts), {original.tag, rare.tag})
            self.assertIn("WORDS", out.getvalue())
            model.side_effect = ValueError("offline")
            self.assertEqual(research.discover(posts, args, {}, f.summary, lambda: posts), {rare.tag})
            self.assertIn("Using word overlap", errors.getvalue())
            args.lexical = True
            self.assertEqual(research.discover(cards(rare), args, {}, f.summary, lambda: cards(rare)), {rare.tag})
            self.assertEqual(model.call_count, 2)
            args.queries = ["absent"]
            self.assertEqual(research.discover(posts, args, {}, f.summary, lambda: posts), set())


if __name__ == "__main__":
    unittest.main()
