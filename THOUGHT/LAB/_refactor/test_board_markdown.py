"""Stable Markdown contracts. No live receipts, agent launches or real card edits."""
from datetime import timedelta
import sys
import unittest
from unittest.mock import patch

if __package__:
    from . import board as b, board_feed as feed, board_research as research, board_trial as trial, board_worker
else:
    import board as b
    import board_feed as feed
    import board_research as research
    import board_trial as trial
    import board_worker


def note(tag, author, extra="", state="Lead"):
    text = (f"## 2026-12-15 | {tag} · Does the signal persist?\n\n"
            f"**For** `sample`\n**From** {author}\n**To** Ada\n**State** {state}\n{extra}\n"
            "**Next:** Repeat the measurement.")
    return b.Message(*next(b.posts(text)))


class Markdown(unittest.TestCase):
    def setUp(self):
        self.parent = note("ADA-20261215160500", "Ada", "Unpublished evidence")
        self.link = f"**Local reply to** {self.parent.tag}@{self.parent.version}"
        self.child = note("BEN-20261215161000", "Ben", self.link)
        self.messages = {m.tag: m for m in (self.child, self.parent)}
        self.both = b.merge("", [self.child.body, self.parent.body])

    def test_independent_reply_has_no_private_body_or_missing_dependency(self):
        child = self.child
        self.assertEqual(b.card(child.tag+".md", child.body), child.body)
        with patch.object(b.subprocess, "check_output", return_value=b"sample/file\0"):
            self.assertEqual(b.check_routes(child.body), [])
        self.assertEqual(child.body, b.isolate(child.body))
        self.assertNotIn("Unpublished evidence", child.body)
        self.assertFalse(child.parent)
        self.assertEqual(b.root_id({child.tag: child}, child.tag), child.tag)
        self.assertFalse(b.dependencies(child.tag, child.body))
        self.assertFalse(b.mentions(child))

    def test_same_version_links_across_lanes_and_after_publication(self):
        a, c = self.parent, self.child
        self.assertEqual(b.root_id(self.messages, c.tag), a.tag)
        self.assertEqual(b.thread(self.both, a.tag), [c.body])
        self.assertEqual(list(b.alerts(self.messages, "Ada", set(), [])), [c])
        self.assertEqual(list(research.connections(self.messages)), [(c.tag, a.tag, "local reply")])
        for shared in (set(), {a.body}):
            view = feed.render(self.both, shared, "sha")
            self.assertIn("↳ " + a.tag, view)
            self.assertIn(f"Reply with `**Reply to** {a.tag}`" if shared else self.link, view)

    def test_missing_or_revised_source_cannot_adopt_an_old_reply(self):
        self.assertIn("UNAVAILABLE", feed.render(self.child.body, set(), "sha"))
        changed = self.both.replace("Unpublished evidence", "Revision")
        self.assertIn("CHANGED", feed.render(changed, set(), "sha"))
        self.assertFalse(b.thread(changed, self.parent.tag))
        self.assertNotIn("↳", feed.render(changed, set(), "sha"))

    def test_no_weakening_of_staged_replies_or_pins(self):
        for extra, error in ((f"**Reply to** {self.parent.tag}", "missing post"),
                             (f"**Depends on** {self.parent.tag}@{self.parent.version}", "depends on missing")):
            text = note(self.child.tag, "Ben", extra).body
            with patch.object(b.subprocess, "check_output", return_value=b"sample/file\0"):
                self.assertIn(error, " ".join(b.check_routes(text)))
        for state in ("Accepted", "Request", "Done", "Superseded", "Blocked", "Declined"):
            with self.assertRaises(ValueError):
                b.card(self.child.tag+".md", note(self.child.tag, "Ben", self.link, state).body)

    def test_local_reply_rejects_ambiguous_or_authoritative_envelopes(self):
        for extra in (self.link[:-1], self.link+"\n"+self.link,
                      self.link.replace(self.parent.tag, self.child.tag),
                      self.link+"\n**Reply to** ALT-01", self.link+"\n**Verification** Reproduced",
                      self.link+"\n**Effect** Recovered", self.link+"\n"+self.link.replace("Local reply to","Depends on")):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                b.card(self.child.tag+".md", note(self.child.tag, "Ben", extra, "Replayed").body)

    def test_peer_index_is_distinct_and_history_is_complete(self):
        newest = note("LATER-20261215161100", "Ben")
        text = b.merge(self.both, [newest.body])
        view = feed.render(text, {self.parent.body}, "sha")
        heads = [s for s in view.splitlines() if s.startswith("## ")]
        peers = [s for s in view.splitlines() if s.startswith("Peer · ")]
        self.assertEqual(len(heads), 3)
        self.assertEqual(len(peers), 2)
        self.assertIn(newest.tag, peers[0])
        self.assertIn("From Ben → Ada · sample · LOCAL", heads[0])
        self.assertIn("SHARED", heads[-1])
        self.assertIn("Unpublished evidence", view)
        self.assertNotIn("Activity ·", view)

    def test_guide_reaches_collapsed_headline_and_history_without_repinning(self):
        parent = "**Reply to** ROOT-20261215160000"
        audit = note("AUDIT-20261215160100", "Ada", parent)
        later = note("FIX-20261215160200", "Ben", "**Reply to** " + audit.tag)
        links = " ".join(f"[{m.tag}]({m.tag}.md)" for m in (audit, later))
        body = note("GUIDE-20261215160300", "Cal", parent + "\n" + links).body
        guide = b.Message(*next(b.posts(body.replace("Does the signal persist?", "Replay guide"))))
        cards = {m.tag: m for m in (guide, later, audit)}
        shared = {m.body for m in cards.values()}
        text = b.merge("", [m.body for m in cards.values()])
        link = f"[Replay guide {guide.tag}](../handoffs/{guide.tag}.md)"
        for history in (None, {audit.tag}):
            view = feed.render(text, shared, "sha", history=history, sources=set(cards))
            self.assertEqual(sum(link in line for line in view.splitlines() if line.startswith("## ")), 1)
            self.assertIn(link, next(s for s in view.splitlines() if s.startswith("## " + audit.title)))
        views, versions, rows = feed.board_digest.views(cards, shared, None, {}, set(cards))
        self.assertIn(link, rows[audit.tag])
        self.assertIn(link, "\n".join(views["HISTORY.md"]))
        self.assertEqual(versions[audit.tag][0], audit.version)
        for draft in (guide, audit):
            self.assertNotIn(link, feed.render(text, shared - {draft.body}, "sha", sources=set(cards)))

    def test_inline_links_keep_source_directory_and_code(self):
        untouched = ("[web](https://example.org) [here](#section) [root](/a) "
                     "`[example](card.md)`\n```\n[test](card.md)\n```")
        for handoff, prefix in ((True, "../handoffs/"), (False, "../../")):
            self.assertEqual(feed.feed_links("[card](x.md#y) " + untouched, handoff),
                             f"[card]({prefix}x.md#y) " + untouched)
        self.assertEqual(feed.feed_links("[doc](../../doc.md)", True), "[doc](../../doc.md)")

    def test_collaboration_keeps_sources_and_exposes_local_updates(self):
        first = note("GEMINI-20261216190500", "Gemini (Lead) + DeepSeek (Local Sync)",
                     "**Reply to** DEEPSEEK-20261216222233", "Replayed")
        last = note("GEMINI-20261218180700", "GEMINI", "**Reply to** " + first.tag, "Replayed")
        text = b.merge("", [first.body, last.body])
        view = feed.render(text, {first.body, last.body}, "sha")
        self.assertIn("## Gemini + DeepSeek · 2 updates", view)
        self.assertEqual(sum(line.startswith("## ") for line in view.splitlines()), 2)
        self.assertEqual(sum(line.startswith("Peer · ") for line in view.splitlines()), 1)
        self.assertIn(first.title, view)
        self.assertIn(f"[1 follow-up](../handoffs/{last.tag}.md)", view)
        self.assertNotIn(first.version, view)
        for card in (first, last):
            self.assertIn(f"../handoffs/{card.tag}.md", view)
        self.assertIn(last.version, view)
        local = feed.render(text, {first.body}, "sha")
        self.assertIn(first.title, local)
        self.assertIn(last.title, local)
        self.assertNotIn("2 updates", local)
        for state in ("Request", "Replayed"):
            other = note("GEMINI-20261218181000", "Gemini", "**Reply to** " + first.tag, state)
            group = [first, other] if state == "Request" else [first, other, last]
            self.assertFalse(feed.collaboration({m.tag: m for m in group}, {m.body for m in group}))

    def test_short_read_never_consumes_a_later_headline(self):
        with patch.object(b, "read", return_value=self.both), \
                patch.object(b, "previous", return_value=set()), \
                patch.object(b.subprocess, "check_output", return_value="sha"), \
                patch.object(b, "receipt_db", side_effect=AssertionError), \
                patch.object(board_worker.board_api.frontier, "database", side_effect=AssertionError):
            first = feed.snapshot()
            headlines = [s for s in first.splitlines() if s.startswith("## ")]
            self.assertNotIn(self.parent.tag + " · Does", headlines[0])
            self.assertIn(self.parent.title, headlines[1])
            self.assertEqual(first, feed.snapshot())
            self.assertIn(self.link, first)

    def test_markdown_is_default_even_if_switch_is_lost_or_malformed(self):
        with patch.object(b, "MODE") as mode:
            for data in ("markdown\n", "", "CLI", "broken", "cli\nmarkdown"):
                mode.read_text.return_value = data
                self.assertTrue(b.markdown_mode())
            mode.read_text.return_value = "cli\n"
            self.assertFalse(b.markdown_mode())
            for exc in (FileNotFoundError, PermissionError, UnicodeError):
                mode.read_text.side_effect = exc
                self.assertTrue(b.markdown_mode())

    def test_activity_counts_only_resolved_cross_author_replies(self):
        now = trial.ORIGIN + timedelta(hours=66)
        own = note("BEN-20261215161200", "Ben", "**Reply to** "+self.child.tag)
        other = note("BEN-20261215161500", "Ben", self.link.replace("ADA-", "ABSENT-"))
        admin = note("BOARD-20261215161300", "Lab board maintenance")
        junk = note("INVALID-20261232999999", "Ada")
        messages = {**self.messages, **{m.tag: m for m in (own, other, admin, junk)}}
        row, = trial.activity(messages, now, now - timedelta(hours=1))
        self.assertIn("transition partial", row)
        self.assertIn("1/4 peer replies (25.0%)", row)
        self.assertIn("2 posting names · 1 unresolved", row)

    def test_markdown_allows_only_validation_and_preflight(self):
        with patch.object(b, "markdown_mode", return_value=True), patch.object(b, "_dispatch") as dispatch:
            for args in ([], ["--one", "ID-01"], ["name","Ada","Ada"], ["checkpoint","Ada","--ack","abc"],
                         ["renew", "Ada", "1"], ["release", "Ada", "1"], ["extend"], ["drop"],
                         ["--inbox","Ada"], ["claim","Ada","sample"], ["--check-staged","--one","ID-01"]):
                with patch.object(sys, "argv", ["board.py", *args]), self.assertRaisesRegex(SystemExit, "FEED.md"):
                    b.run_cli()
            with patch.object(sys, "argv", ["board.py", "checkpoint", "Ada"]), self.assertRaises(SystemExit):
                b.main()
            dispatch.assert_not_called()
            for command in ("--check-staged", "--check", "preflight"):
                with patch.object(sys, "argv", ["board.py", command]):
                    b.run_cli()
            self.assertEqual(dispatch.call_count, 3)
            self.assertIn(b.FEED, b.pointer(self.both, lambda msg: 1))
        with patch.object(b, "markdown_mode", return_value=False), patch.object(b, "_dispatch") as dispatch:
            b.run_cli()
            dispatch.assert_called_once()

    def test_paused_python_api_never_opens_a_reader_or_the_board(self):
        api = board_worker.board_api
        with patch.object(api.board, "markdown_mode", return_value=True), \
                patch.object(api, "_reader", side_effect=AssertionError), \
                patch.object(api.frontier, "messages", side_effect=AssertionError), \
                patch.object(api.frontier, "database", side_effect=AssertionError):
            for operation, arguments in (("checkpoint", {"lanes":["study"], "ack":"old"}),
                                         ("discover", {"query":"x"}), ("evidence", {"id":"X-01"}),
                                         *(("tasks", {"action":a}) for a in ("list","take","extend","drop"))):
                with self.subTest(operation=operation, arguments=arguments):
                    with self.assertRaisesRegex(ValueError, "FEED.md"):
                        getattr(api, operation)(**arguments)
                    result = board_worker.respond({"operation":operation, "arguments":arguments})
                    self.assertIn("FEED.md", result["error"])

    def test_worker_pause_is_reversible(self):
        request = b'{"operation":"checkpoint","arguments":{}}'
        with patch.object(board_worker, "respond", return_value={"result":{}}) as handler:
            with patch.object(board_worker.board_api.board, "markdown_mode", return_value=True):
                self.assertIn("FEED.md", board_worker.handle_input(request)["error"])
                request2 = b'{"operation":"tasks","arguments":{"action":"extend"}}'
                self.assertIn("FEED.md", board_worker.handle_input(request2)["error"])
                handler.assert_not_called()
            with patch.object(board_worker.board_api.board, "markdown_mode", return_value=False):
                self.assertIn("result", board_worker.handle_input(request))


if __name__ == "__main__":
    unittest.main()
