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

    def test_changed_local_link_stays_separate(self):
        msg = note("BEN-20261215120700", "Ben", f"**Local reply to** {self.a.tag}@" + "0"*64)
        msgs = {self.a.tag: self.a, msg.tag: msg}
        with patch.object(digest.board_verify, "_local_rows", return_value={}):
            flags = digest.review(msgs)
        views, versions, _ = digest.views(msgs, {self.a.body}, None, flags, set())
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
