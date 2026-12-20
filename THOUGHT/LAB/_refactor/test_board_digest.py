"""No writes to real cards, views or agent checkpoints."""
import argparse
import unittest
from unittest.mock import patch

if __package__:
    from . import board_digest as digest, board_feed as feed
    from .test_board_markdown import note
else:
    import board_digest as digest
    import board_feed as feed
    from test_board_markdown import note


class Digest(unittest.TestCase):
    def setUp(self):
        self.a = note("ADA-20261215120000", "Ada", "Old question", "Request")
        self.b = note("BEN-20261215120500", "Ben", "**Reply to** " + self.a.tag, "Done")
        self.c = note("CAL-20261215120600", "Cal", "**Reply to** " + self.a.tag, "Lead")
        self.cards = {m.tag: m for m in (self.c, self.b, self.a)}

    def test_one_thread_keeps_forks_states_and_sources(self):
        views, versions, rows = digest.views(self.cards, {self.a.body, self.b.body},
                                            {self.a.body}, {}, set(self.cards))
        self.assertEqual([v[1] for v in versions.values()], ["LOCAL", "COMMITTED", "PUBLISHED"])
        self.assertEqual(len([l for l in views["THREADS.md"] if l.startswith("- ")]), 1)
        now = "\n".join(views["NOW.md"])
        self.assertIn("Request", now)
        self.assertIn("Done", now)
        self.assertNotIn("Old question", now)
        history = "\n".join(views["HISTORY.md"])
        for tag, card in self.cards.items():
            self.assertIn(tag + ".md", history)
            self.assertIn(card.version, history)
            self.assertNotIn(card.version, rows[tag])

    def test_direct_followups_reachable_from_original_headline(self):
        audit = note("AUDIT-20261215120900", "Di",
                     f"**Reply to** {self.a.tag}\n**Cost correction.** Count both passes.")
        cards = {**self.cards, audit.tag: audit}
        bodies = [m.body for m in cards.values()]
        shared = set(bodies) - {self.c.body}
        view = feed.render(digest.board.merge("", bodies), shared, "sha",
                           history={self.a.tag}, sources=set(cards))
        line = next(l for l in view.splitlines() if l.startswith("## " + self.a.title))
        self.assertIn(f"[3 follow-ups](RELATIONS.md#replies-to-{self.a.tag.lower()})", line)
        self.assertIn(f"[Done](../handoffs/{self.b.tag}.md)", line)
        self.assertIn(f"[Cost correction](../handoffs/{audit.tag}.md)", line)
        views, versions, _ = digest.views(cards, shared, None, {}, set(cards))
        group = "\n".join(views["RELATIONS.md"]).split("### Replies to " + self.a.tag)[1]
        for tag in set(cards) - {self.a.tag}:
            self.assertEqual(group.count(f"../handoffs/{tag}.md"), 1)
        self.assertIn("LOCAL", group)
        self.assertEqual(versions[self.a.tag][0], self.a.version)
        companion = "\n".join(views[digest.board.COMPANION])
        line = next(l for l in companion.splitlines() if l.startswith("## Update · " + self.a.title))
        self.assertIn(f"[Cost correction]({audit.tag}.md)", line)
        self.assertIn(f"[3 follow-ups](../.board-local/RELATIONS.md#replies-to-{self.a.tag.lower()})", line)
        self.assertIn(f"[Original]({self.a.tag}.md)", line)
        self.assertNotIn("Count both passes", companion)
        self.assertEqual(list(digest.board.posts(companion)), [])

    def test_companion_collision_does_not_stop_feed_or_touch_existing_file(self):
        with patch.object(feed, "check_ignored", side_effect=ValueError("tracked")), \
                patch.object(feed, "publish") as publish, patch.object(feed.sys, "stderr"):
            feed.publish_companion("generated")
            publish.assert_not_called()

    def test_companion_is_not_a_card_or_a_source_for_navigation(self):
        with patch.object(digest.board.CARDS.__class__, "glob",
                          return_value=[digest.board.CARDS / digest.board.COMPANION]), \
                patch.object(digest.board.BOARD.__class__, "read_text", return_value="") as read:
            self.assertFalse(digest.board.read(strict=True).strip())
            read.assert_called_once()

    def test_paused_workflow_warning_spares_validation(self):
        for command in ("impact ID", "identity Ada", "--lane sample", "--check", "--check-staged", "preflight"):
            body = note("BOARD-20261215120500", "Ben").body.replace(
                "Repeat the measurement.", f"Run `python3 -B _refactor/board.py {command}`")
            with patch.object(digest.board, "markdown_mode", return_value=True):
                line = next(l for l in feed.render(body, {body}, "sha").splitlines() if l.startswith("## "))
            self.assertEqual("Historical CLI advice" in line, command not in ("--check", "--check-staged", "preflight"))

    def test_changed_local_link_stays_separate(self):
        msg = note("BEN-20261215120700", "Ben", f"**Local reply to** {self.a.tag}@" + "0"*64)
        msgs = {self.a.tag: self.a, msg.tag: msg}
        with patch.object(digest.board_verify, "_local_rows", return_value={}):
            flags = digest.review(msgs)
        views, versions, _ = digest.views(msgs, {self.a.body}, None, flags, set())
        self.assertNotIn("follow-up", "\n".join(views["HISTORY.md"]))
        self.assertNotIn(self.a.tag, "\n".join(views[digest.board.COMPANION]))
        self.assertEqual(versions[self.a.tag][1], "SHARED")
        self.assertIn("local link unavailable", versions[msg.tag][2])
        self.assertEqual(sum(l.startswith("- ") for l in views["THREADS.md"]), 2)

    def test_delta_does_not_consume_a_checkpoint(self):
        before = {"a": ["v", "LOCAL"], "b": ["v", "LOCAL"], "gone": []}
        after = {"a": ["v", "LOCAL"], "b": ["v", "COMMITTED"], "new": []}
        for _ in range(2):
            result = list(feed.changes_since(before, after, {k: k for k in after}))
            self.assertEqual(result[:2], ["b", "new"])
            self.assertIn("gone", result[2])
        self.assertEqual(list(feed.changes_since(after, after, {})), [])

    def test_checkpoint_names_cannot_escape(self):
        for name in ["", "../FEED", "/path", ".feed-next", "a"*65]:
            with self.assertRaises(argparse.ArgumentTypeError):
                feed.checkpoint_name(name)

    def test_full_headline_and_cross_thread_relations_survive_compaction(self):
        from dataclasses import replace
        long = replace(self.c, title="2026-12-15 | " + self.c.tag + " · " + "x" * 130 + " deep link")
        msg = note("DEE-20261215121000", "Dee",
                   f"**Depends on** {self.a.tag}@{self.a.version}\nSee {self.b.tag} for the decision.")
        cards = {**self.cards, long.tag: long, msg.tag: msg}
        views, _, _ = digest.views(cards, set(), None, {}, set(cards))
        self.assertIn("deep link", "\n".join(views["HISTORY.md"]))
        self.assertNotIn("deep link", "\n".join(views["NOW.md"]))
        for source, kind, target in digest.relations(cards):
            self.assertTrue(any(source in row and target in row and kind in row
                                for row in views["RELATIONS.md"]))
        self.assertIn((msg.tag, "depends", self.a.tag), list(digest.relations(cards)))
        self.assertIn((msg.tag, "mentions", self.b.tag), list(digest.relations(cards)))

    def test_trailing_newline_pin_is_findable_but_still_fails_validation(self):
        import hashlib
        version = hashlib.sha256((self.a.body + "\n").encode()).hexdigest()
        reply = note(self.b.tag, "Ben", f"**Local reply to** {self.a.tag}@{version}")
        cards = {self.a.tag: self.a, reply.tag: reply}
        self.assertFalse(reply.conversation_parent(cards))
        self.assertEqual(list(digest.relations(cards)), [
            (reply.tag, "local reply (trailing LF, review)", self.a.tag)])

    def test_private_notes_require_exact_card_version_and_intact_inventory(self):
        import hashlib
        import json
        from unittest.mock import Mock
        path = Mock()
        path.is_symlink.return_value = path.parent.is_symlink.return_value = False
        records = {self.a.tag: {"version": self.a.version, "role": "source only", "files": []}}
        data = {"version": 1, "records": records,
                "checksum": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()}
        path.read_text.return_value = json.dumps(data)
        self.assertEqual(digest.source_review(self.cards, path)[self.a.tag], "source only")
        changed = {self.a.tag: note(self.a.tag, "Ada", "new")}
        self.assertIn("outdated", digest.source_review(changed, path)[self.a.tag])
        data["checksum"] = "bad"
        path.read_text.return_value = json.dumps(data)
        with self.assertRaises(ValueError):
            digest.source_review(self.cards, path)

    def test_archived_source_is_searchable_but_not_current(self):
        tag = self.c.tag
        views, versions, rows = digest.views(self.cards, set(), set(), {}, set(self.cards),
                                              archived={tag})
        self.assertEqual(versions[tag][1], "ARCHIVED")
        self.assertIn("../.board-archive/" + tag + ".md", rows[tag])
        for name in ("HISTORY.md", "RELATIONS.md"):
            self.assertIn(tag, "\n".join(views[name]))
        self.assertNotIn(tag, "\n".join(views["NOW.md"]))
