"""Connections are for discovery. Historical references still need review."""
from dataclasses import replace
import hashlib
import subprocess
import unittest
from unittest.mock import patch

if __package__:
    from . import board_connections as links, board_feed as feed
    from .test_board_markdown import note
else:
    import board_connections as links
    import board_feed as feed
    from test_board_markdown import note


class Connections(unittest.TestCase):
    def test_incremental_removals_renames_and_new_cards(self):
        index = links.References()
        with patch.object(index, "scan", side_effect=[
                {"old.py": {"A-1"}, "b.md": {"B-2"}}, {"new.py": {"C-3"}}]) as scan:
            self.assertEqual(index.read("one", {"A-1"}), [("A-1", "old.py")])
            self.assertEqual(index.read("one", {"B-2"}), [("B-2", "b.md")])
            with patch.object(subprocess, "check_output", return_value=b"old.py\0new.py\0"):
                self.assertEqual(index.read("two", {"A-1", "B-2", "C-3"}),
                                 [("B-2", "b.md"), ("C-3", "new.py")])
            self.assertEqual(scan.call_count, 2)
            scan.assert_called_with("two", ["old.py", "new.py"])

    def test_repeated_mentions_and_metadata(self):
        raw = b"".join(b"abc:" + path + b"\0ADA-01\n" for path in (
            b"file name.py", b"file name.py", b"_refactor/handoffs/card.md",
            b"_refactor/board_history/neo.json", b"HORMIGUA_MESSAGE_BOARD.md",
            b"_refactor/board_pins_20261219.tsv"))
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, raw)):
            self.assertEqual(links.References().read("abc", {"ADA-01"}), [("ADA-01", "file name.py")])

    def test_original_requires_both_hashes(self):
        text = "## preserved\n"
        body = text + links.MARKER + "limited sample only"
        record = {"original_sha256": hashlib.sha256(text.encode()).hexdigest(),
                  "original_version": hashlib.sha256(text.strip().encode()).hexdigest()}
        self.assertTrue(links.original(body, record))
        self.assertFalse(links.original(body.replace("preserved", "changed"), record))
        self.assertFalse(links.original(body, dict(record, original_version="bad")))

    def test_new_version_reopens_full_text(self):
        msg = note("ADA-20261215120000", "Ada", "private detail")
        record = {"version": msg.version, "original_version": msg.version}
        with patch.object(links, "GROUPS", {"audit": "Audit"}), \
                patch.object(links.Path, "read_text", return_value=links.json.dumps({msg.tag: record})):
            history = links.records({msg.tag: msg})
            short = feed.render(msg.body, set(), "abc", history=history)
            self.assertIn(msg.tag, short)
            self.assertIn("Grouped history", short)
            self.assertNotIn("private detail", short)
            changed = replace(msg, body=msg.body + "\nnew detail")
            self.assertEqual(links.records({msg.tag: changed}), {})
            self.assertIn("new detail", feed.render(changed.body, set(), "def"))

    def test_missing_private_card_has_recovery_pointer_only(self):
        missing = {}
        with patch.object(links, "GROUPS", {"local": "Local"}), \
                patch.object(links.Path, "read_text", return_value='{"ADA-01": {}}'):
            self.assertEqual(links.records({}, missing=missing), {})
        views = {"RELATIONS.md": [], "THREADS.md": []}
        links.append_views(views, {}, {}, {}, [], missing)
        self.assertIn("ADA-01 · unavailable here", "\n".join(views["RELATIONS.md"]))

    def test_scan_failure_does_not_advance_revision(self):
        index = links.References()
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 128)):
            with self.assertRaises(RuntimeError):
                index.read("broken", {})
        self.assertIsNone(index.head)
