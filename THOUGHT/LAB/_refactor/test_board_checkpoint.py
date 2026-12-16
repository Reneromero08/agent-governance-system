"""Regression tests for optional compact CLI delivery and the shared live board."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import os
import sqlite3
import unittest
from unittest.mock import patch

if __package__:
    from . import board_api as api, frontier as f
    from .test_board_research import append
    from .test_frontier import NOW, finding, note, relying
else:
    import board_api as api
    import frontier as f
    from test_board_research import append
    from test_frontier import NOW, finding, note, relying


class IsolatedBoard(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(api.board, "markdown_mode", return_value=False))
        self.uri = f"file:compact-{id(self)}?mode=memory&cache=shared"
        self.db = sqlite3.connect(self.uri, uri=True)
        self.addCleanup(self.db.close)
        self.db.executescript(f.SCHEMA)
        self.posts = {}
        self.profile = {"agent_id": "worker-a", "identity_status": "registered"}
        self.enterContext(patch.dict(os.environ, LAB_BOARD_USAGE="0"))
        self.enterContext(patch.object(f.identity, "resident", return_value=self.profile))
        self.enroll = self.enterContext(patch.object(f.identity, "enroll"))
        self.live = self.enterContext(patch.object(f, "messages", return_value=self.posts))
        self.enterContext(patch.object(f, "database", side_effect=self.connect))
        self.enterContext(patch.object(f, "inventory", return_value=set()))
        self.enterContext(patch.object(f, "graph_links", return_value={}))
        self.local = self.enterContext(patch.object(f.ops, "local_only", return_value=set()))
        self.enterContext(patch.object(f.time, "time", return_value=NOW))
        self.model = self.enterContext(patch.object(f.research, "similarities", side_effect=AssertionError))

    def connect(self, preview):
        db = sqlite3.connect(self.uri, uri=True)
        if preview:
            db.execute("PRAGMA query_only=ON")
        return db

    def add(self, *cards):
        self.posts.update((m.tag, m) for m in cards)

    def cli(self, *args, error=False):
        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            if error:
                with self.assertRaises(SystemExit) as failure:
                    f.main(args)
                self.assertEqual(failure.exception.code, 2)
            else:
                f.main(args)
        return stdout.getvalue(), stderr.getvalue()

    def page(self, *args, reader="Ada", error=False):
        return self.cli("checkpoint", reader, "--lane", "study", "--compact", *args, error=error)[0]

    def delivered(self):
        return self.db.execute("SELECT reader,event FROM delivered ORDER BY reader,event").fetchall()


class CompactDelivery(IsolatedBoard):
    def test_overlapping_scopes_and_independent_readers_use_one_ledger(self):
        self.profile.update(agent_id=None, identity_status="unconfigured")
        self.add(note("A-01"), note("B-01", lane="parent"))
        paired = self.page("--lane", "parent").split()[-1]
        self.cli("checkpoint", "Ada", "--lane", "parent", "--lane", "study", "--compact",
                 "--ack", paired, error=True)
        single = self.page().split()[-1]
        self.cli("checkpoint", "Ben", "--lane", "study")
        self.page("--ack", single)
        self.page("--lane", "parent", "--ack", paired, error=True)
        remaining = self.page("--lane", "parent")
        self.assertNotIn("A-01", remaining)
        self.assertIn("B-01", remaining)
        self.assertEqual(self.delivered(), [("ada", "card:A-01"), ("ben", "card:A-01")])

    def test_mcp_rejects_same_version_with_new_visible_context(self):
        self.db.executescript("INSERT INTO reader_bindings VALUES('worker-a','ada');")
        old = f.Event(3, "card:C-01", "same", "REPLY C-01")
        with patch.object(f, "events", return_value=[old]):
            receipt = api.checkpoint(["study"])["receipt"]
        with patch.object(f, "events", return_value=[replace(old, line="REPLY C-01 · cites P-01")]):
            with self.assertRaisesRegex(ValueError, "Page changed"):
                api.checkpoint(["study"], ack=receipt)
        self.assertEqual(self.delivered(), [])

    def test_cut_by_bytes_or_lines_and_partial_page_preserves_unseen_siblings(self):
        own = note("OWN-01", author="Ada")
        first = relying(finding("PEER-01", reply=own.tag), own)
        first = replace(first, body=first.body.replace("Overlap", "Δ" * 2000))
        self.add(first, own, note("ROOT-01"), note("SIB-01", reply="ROOT-01"))
        full, _ = self.cli("checkpoint", "Ada", "--lane", "study", "--preview")
        self.assertGreater(len(full.encode()), 4000)
        page = self.page("--limit", "1")
        self.assertIn("REPLY Refuted PEER-01 · cites OWN-01", page)
        self.assertNotIn("Δ", page)
        self.assertNotIn("private evidence", page)
        self.assertIn("+2 pending", page)
        self.assertNotIn("--ack", page.splitlines()[0])
        self.assertNotIn("--ack", page.encode()[:40].decode())
        self.assertEqual(self.page("--limit", "1"), page)
        self.assertEqual(self.delivered(), [])
        self.assertEqual(f.identity.bindings(self.db), {})
        token = page.split()[-1]
        self.page("--limit", "1", "--ack", token[:-1], error=True)
        self.assertEqual(self.page("--limit", "1", "--ack", token), "Recorded 1 · 2 pending\n")
        self.assertEqual(f.identity.bindings(self.db), {"worker-a": "ada"})
        self.assertEqual(self.delivered(), [("ada", "card:PEER-01")])
        self.page("--limit", "1", "--ack", token, error=True)
        tail = api.checkpoint(["study"])
        self.assertEqual(tail["pending"], 1)
        self.assertEqual(len(tail["alerts"]), 1)
        api.checkpoint(["study"], ack=tail["receipt"])
        last = self.page("--all")
        self.assertIn("SIB-01", last)
        self.page("--all", "--ack", last.split()[-1])
        self.assertEqual(self.page(), "No updates.\n")
        self.assertEqual(api.checkpoint(["study"])["alerts"], [])
        self.assertEqual(self.db.execute("SELECT runs,alerts FROM checkpoint_totals").fetchone(), (3, 3))

    def test_acks_cover_reader_scope_identity_rendering_versions_and_enrollment(self):
        card = note("CARD-01")
        self.add(card)
        token = self.page().split()[-1]
        for args in (("--all",), ("--lane", "parent"), ("--limit", "1"), ("--no-enroll",),
                     ("--plan", "x"), ("--preview",), ("--explain", card.tag)):
            self.page(*args, "--ack", token, error=True)
        self.page("--ack", token, reader="Ben", error=True)
        self.profile["agent_id"] = "worker-b"
        self.page("--ack", token, error=True)
        self.profile["agent_id"] = "worker-a"
        with patch.object(f.board_checkpoint, "index", return_value="different\n"):
            self.page("--ack", token, error=True)
        self.add(append(card, "silent edit"))
        self.page("--ack", token, error=True)
        self.add(card)
        self.db.executescript("INSERT INTO reader_bindings VALUES('worker-a','ada');")
        self.page("--ack", token, error=True)
        self.assertEqual(self.delivered(), [])
        other = api.checkpoint(["study"])
        self.page("--ack", other["receipt"], error=True)
        token = self.page().split()[-1]
        api.checkpoint(["study"], ack=other["receipt"])
        self.page("--ack", token, error=True)
        self.assertEqual(self.db.execute("SELECT runs FROM checkpoint_totals").fetchone(), (1,))

    def test_restored_review_is_rearmed_only_on_ack(self):
        self.db.executescript("INSERT INTO reader_bindings VALUES('worker-a','ada');")
        source = note("A-01", author="Ada")
        child = relying(note("B-01", author="Ada"), source)
        self.add(append(source, "changed"), child)
        warning = self.page()
        self.assertIn("RECHECK B-01", warning)
        self.page("--ack", warning.split()[-1])
        self.add(source)
        restored = self.page()
        self.assertIn("restored notices (1)", restored)
        self.assertEqual(self.delivered(), [("ada", "review:B-01")])
        self.add(append(source, "changed"))
        self.page("--ack", restored.split()[-1], error=True)
        self.add(source)
        self.page("--ack", restored.split()[-1])
        self.assertEqual(self.delivered(), [])
        self.add(append(source, "changed"))
        self.assertIn("RECHECK B-01", self.page())
        self.page("--ack", warning.split()[-1], error=True)
        self.assertEqual(self.delivered(), [])

    def test_no_enrollment_until_matching_ack_and_no_advancement_on_failed_flush(self):
        self.profile.update(agent_id=None, identity_status="unconfigured")
        self.add(note("NEW-01"))
        token = self.page().split()[-1]
        self.page("--ack", "0" * 64, error=True)
        with patch("builtins.print", side_effect=BrokenPipeError), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                f.main(["checkpoint", "ada", "--lane", "study", "--compact", "--ack", token])
        self.enroll.assert_not_called()
        self.assertEqual(self.delivered(), [])
        self.page("--ack", token)
        self.enroll.assert_called_once()
        self.assertEqual(self.delivered(), [("ada", "card:NEW-01")])

    def test_options_never_fall_back_to_normal_delivery(self):
        self.add(note("A-01"))
        for args in (("--limit", "2"), ("--ack", "0" * 64), ("--compact", "--limit", "0"),
                     ("--compact", "--ack", ""), ("--compact", "--explain", "A-01")):
            self.cli("checkpoint", "Ada", "--lane", "study", *args, error=True)
        self.assertEqual(self.delivered(), [])
        self.assertEqual(f.identity.bindings(self.db), {})


class Continuity(IsolatedBoard):
    def test_placeholder_previews_are_read_only_and_existing_bad_key_is_preserved(self):
        self.profile.update(agent_id=None, identity_status="unconfigured")
        self.add(note("A-01"))
        for name in ("UnDefined", " null ", "NONE", "$READER", "${AGENT}", "{{ agent_name }}"):
            _, err = self.cli("checkpoint", name, "--lane", "study", error=True)
            self.assertIn("Unresolved reader", err)
            self.assertIn("--preview", err)
            self.assertIn("A-01", self.cli("checkpoint", name, "--lane", "study", "--preview")[0])
            with self.assertRaises(ValueError):
                f.identity.bind_launcher(self.db, name, "agent")
        self.enroll.assert_not_called()
        self.assertEqual(f.identity.bindings(self.db), {})
        self.db.executescript("INSERT INTO reader_bindings VALUES('worker-a','undefined');")
        self.profile.update(agent_id="worker-a", identity_status="registered")
        self.cli("identity", "undefined", "--bind", "worker-a", error=True)
        self.cli("identity", "undefined", "--agent-id", error=True)
        self.cli("checkpoint", "Ada", "--lane", "study", error=True)
        data = api.checkpoint(["study"])
        with self.assertRaisesRegex(ValueError, "Unresolved reader"):
            api.checkpoint(["study"], ack=data["receipt"])
        self.assertEqual(f.identity.bindings(self.db), {"worker-a": "undefined"})
        self.assertEqual(self.delivered(), [])
        self.cli("identity", "undefined", "--unbind", "worker-a")
        self.assertTrue(f.identity.paused(self.db, "undefined"))
        self.cli("checkpoint", "Undefined behaviour (group 2)", "--lane", "study")
        self.assertEqual(self.delivered(), [("undefined behaviour (group 2)", "card:A-01")])

    def test_qualified_comparison_is_private_and_does_not_merge_or_replay(self):
        self.add(note("OLD-01", author="Ada (group)", lane="remote"))
        self.db.executescript("""
            INSERT INTO delivered VALUES('ada','card:X-01','same'), ('ada (group)','card:X-01','same'),
                ('ada','card:Y-01','older'), ('ada (group)','card:Y-01','newer');
            INSERT INTO pins VALUES('ada','X-01','secret','body','digest');
        """)
        self.assertNotIn("Histories", self.page(reader="Ben"))
        self.assertNotIn("Histories", self.page(reader="Ada"))
        page = self.page(reader="Ada (group)")
        self.assertIn('Card versions also delivered to "ada" · 1', page)
        self.assertNotIn("secret", page)
        self.assertNotIn("X-01", page)
        self.page("--ack", page.split()[-1], reader="Ada (group)")
        self.db.executescript("UPDATE delivered SET version='newer' WHERE event='card:Y-01';")
        self.assertEqual(self.page(reader="Ada (group)"), "No updates.\n")
        self.assertIn('also delivered to "ada" · 2', self.cli("identity", "Ada (group)")[0])
        self.assertEqual(len(self.delivered()), 5)
        self.assertEqual(self.db.execute("SELECT reader,path FROM pins").fetchall(), [("ada", "secret")])

    def test_only_accepting_author_sees_possible_completion_until_its_evidence_changes(self):
        ask = note("ASK-01", "Request", to="Ada", lane="remote")
        accepted = note("YES-02", "Accepted", author="Ada", reply=ask.tag, lane="remote")
        done = note("DONE-03", "Done", author="Ada", reply=ask.tag, lane="remote")
        other = append(note("OTHER-04", "Done", author="Ben", reply=ask.tag), "**Evidence:** control")
        self.add(ask, accepted, done, other)
        self.assertNotIn("possible completion", self.page())
        evidence = append(done, "**Evidence:** control")
        self.add(evidence)
        self.assertNotIn("possible completion", self.page(reader="Ben"))
        match = self.page()
        self.assertIn("CHECK YES-02 possible completion DONE-03 · board.py decisions YES-02", match)
        self.page("--ack", match.split()[-1])
        self.assertIn(accepted.tag, f.outstanding(self.posts))
        self.assertNotIn("possible completion", self.page())
        self.add(append(evidence, "new control"))
        self.assertIn("possible completion", self.page())
        self.add(done)
        cleared = self.page()
        self.assertIn("restored", cleared)
        self.page("--ack", cleared.split()[-1])
        self.add(evidence)
        self.assertIn("possible completion", self.page())
        fields, _ = self.cli("close", "Ada", accepted.tag, done.tag)
        self.assertIn("**Reply to** YES-02", fields)
        self.assertIn(accepted.tag, f.outstanding(self.posts))
        self.add(append(note("ACK-05", "Done", author="Ada", reply=accepted.tag), "**Evidence:** see DONE-03"))
        self.assertNotIn("possible completion", self.page())
        self.assertNotIn(accepted.tag, f.outstanding(self.posts))


class LiveResearch(IsolatedBoard):
    def setUp(self):
        super().setUp()
        self.source = append(note("ROOT-01"), "unusualterm")
        self.step = relying(note("STEP-02", reply=self.source.tag), self.source)
        self.tip = relying(note("TIP-03", reply=self.step.tag), self.step)
        self.add(self.source, self.step, self.tip)

    def test_file_only_drift_during_search_and_ack_skips_repeated_inference(self):
        changed = False

        def infer(queries, cards):
            nonlocal changed
            changed = True
            return [[1., 0., 0.]]

        self.model.side_effect = infer
        with patch.object(f.board_verify, "drift",
                          side_effect=lambda *a: {"ROOT-01": ["input.py"]} if changed else {}):
            out = self.page("--plan", "unusualterm")
            self.assertIn("RECHECK ROOT-01 (artifact drift input.py)", out)
            self.page("--plan", "unusualterm", "--ack", out.split()[-1])
            self.assertEqual(self.model.call_count, 1)
            self.assertEqual(len(self.delivered()), 3)

    def test_batched_fallback_keeps_both_questions_and_uses_only_new_evidence(self):
        new = append(note("FRESH-01"), "unusualterm alternate")
        self.live.side_effect = [self.posts, {new.tag: new}]
        self.model.side_effect = None
        self.model.return_value = [[1., 0., 0.], [0., 0., 1.]]
        out, err = self.cli("discover", "unusualterm", "alternate", "--all")
        self.assertEqual(out.count("Leads for"), 2)
        self.assertEqual(out.count("WORDS"), 2)
        self.assertNotIn(self.tip.tag, out)
        self.assertNotIn(self.source.tag, out)
        self.assertEqual(err.count("Board changed"), 1)
        self.model.assert_called_once()

    def test_discover_plan_and_api_retry_changed_board_with_current_scopes_and_links(self):
        revised = append(self.source, "correction")
        replacement = append(note("NEW-04", lane="remote"), "unusualterm")
        latest = {m.tag: m for m in (revised, self.step, replacement)}
        self.model.side_effect = lambda queries, cards: [[0.0, 0.0, 1.0] for q in queries]
        self.live.side_effect = [self.posts, latest]
        out, err = self.cli("discover", "unusualterm", "--lane", "study", "--related")
        self.assertIn("Using word overlap", err)
        self.assertIn("WORDS", out)
        self.assertIn("RECHECK", out)
        self.assertIn("stale pin", out)
        self.assertNotIn(replacement.tag, out)
        self.assertNotIn(self.tip.tag, out)
        self.live.side_effect = [self.posts, latest, latest]
        out, err = self.cli("checkpoint", "Ada", "--plan", "unusualterm", "--preview")
        self.assertIn("Using word overlap", err)
        self.assertNotIn("Discovery skipped", err)
        self.assertIn(replacement.tag, out)
        self.assertNotIn(self.tip.tag, out)
        self.live.side_effect = [self.posts, latest]
        data = api.discover("unusualterm", semantic=True, related=True, lanes=["study"])
        self.assertIn("Using word overlap", data["warnings"][0])
        self.assertEqual(data["scope"], 2)
        self.assertEqual([row["id"] for row in data["matches"]], [revised.tag])
        self.assertNotIn("cosine", data["matches"][0])
        self.assertIn("recheck", data["related"][0])
        self.assertEqual(self.model.call_count, 3)
        self.assertEqual(self.delivered(), [])

    def test_empty_fresh_snapshot_never_falls_back_to_stale_matches(self):
        self.model.side_effect = None
        self.model.return_value = [[1., 0., 0.]]
        self.live.side_effect = [self.posts, {}]
        out, err = self.cli("discover", "unusualterm")
        self.assertIn("Board changed", err)
        self.assertEqual(out, "No cards in scope.\n")

    def test_pointers_require_a_current_two_step_path_and_leave_raw_text_unchanged(self):
        def thread():
            text = "\n\n".join(m.body for m in self.posts.values())
            with patch.object(f.board, "read", return_value=text), \
                    patch.object(f.board.sys, "argv", ["board.py", "--thread", self.step.tag]), \
                    redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                f.board.main()
            return out.getvalue(), err.getvalue()
        for out, err in (self.cli("impact", self.source.tag), thread()):
            self.assertNotIn("board.py trail", out)
            self.assertEqual(err.count("board.py trail ROOT-01"), 1)
        self.add(append(self.source, "new data"))
        self.assertNotIn("board.py trail", thread()[1])
        self.assertNotIn("board.py trail", self.cli("impact", self.source.tag)[1])
        _, err = self.cli("cite", self.tip.tag, error=True)
        self.assertIn("changed ROOT-01", err)
        self.assertIn("board.py impact TIP-03", err)
        self.local.return_value = {self.source.tag}
        out, err = self.cli("cite", self.source.tag)
        self.assertIn("board.py audit --local ROOT-01", err)
        self.assertEqual(out, f"**Depends on** ROOT-01@{self.posts[self.source.tag].version}\n")

    def test_local_counts_are_opt_in_and_exclude_previews_and_failed_acknowledgments(self):
        self.db.executescript("INSERT INTO reader_bindings VALUES('worker-a','ada');")
        with patch.object(f.identity, "existing", return_value=self.uri) as path:
            self.cli("impact", self.source.tag)
            self.cli("trail", self.source.tag)
            path.assert_not_called()
            with patch.dict(os.environ, LAB_BOARD_USAGE="1"):
                token = self.page().split()[-1]
                self.page("--ack", "0" * 64, error=True)
                path.assert_not_called()
                self.page("--ack", token)
                self.page("--ack", token, error=True)
                self.cli("impact", self.source.tag)
                self.cli("trail", self.source.tag)
                api.checkpoint(["study"], ack=api.checkpoint(["study"])["receipt"])
                self.assertEqual(self.db.execute("SELECT * FROM usage_totals").fetchall(), [(1, 1, 1, 1, 1)])
                self.assertIn("trail views 1", self.cli("metrics")[0])
                with patch.object(f.identity, "existing", side_effect=ValueError):
                    self.assertIn("current downstream", self.cli("trail", self.source.tag)[0])


if __name__ == "__main__":
    unittest.main()
