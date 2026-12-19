"""Exact historical matches must never generalize to new cards or changed files."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import board, board_digest, frontier
else:
    import board
    import board_digest
    import frontier


def message(tag):
    raw = (board.CARDS / (tag + ".md")).read_text(encoding="utf-8")
    return board.Message(*next(board.posts(board.card(tag + ".md", raw))))


class HistoricalCitations(unittest.TestCase):
    def setUp(self):
        self.rows = [row.split("\t") for row in board.CITATIONS.read_text().splitlines()]

    def test_exact_reviewed_files_only(self):
        self.assertEqual(len(self.rows), 12)
        self.assertEqual(sum(row[2] == "file" for row in self.rows), 7)
        for left, right, mode, pin, _, _ in self.rows:
            with self.subTest(consumer=left, source=right):
                child, source = message(left), message(right)
                actual = board.dependencies(left, child.body).get(right)
                if not actual:
                    actual = board.LOCAL_REPLY.search(child.body)[2]
                    self.assertEqual(child.conversation_parent({right: source}), right)
                self.assertEqual(pin, actual)
                self.assertNotEqual(pin, source.version)
                self.assertTrue(board.historical_citation(child, source, pin))
                self.assertFalse(board.historical_citation(child, source, "0" * 64))
                self.assertFalse(board.historical_citation(replace(child, tag="NEW-01"), source, pin))
                self.assertFalse(board.historical_citation(replace(child, body=child.body + "!"), source, pin))
                self.assertFalse(board.historical_citation(child, replace(source, body=source.body + "!"), pin))

    def test_corrupt_ledger_and_changed_file_bytes(self):
        left, right, _, pin, _, _ = self.rows[0]
        child, source = message(left), message(right)
        read = Path.read_bytes
        for target in (board.CITATIONS, board.CARDS / (left + ".md"), board.CARDS / (right + ".md")):
            with patch.object(Path, "read_bytes", lambda p: read(p) + (b"\n" if p == target else b"")):
                self.assertFalse(board.historical_citation(child, source, pin))

    def test_staged_uses_index_only(self):
        left, right, _, pin, _, _ = self.rows[0]
        child, source = message(left), message(right)
        data = {":./" + p.relative_to(board.BOARD.parent).as_posix(): p.read_bytes()
                for p in (board.CITATIONS, board.CARDS / (left + ".md"), board.CARDS / (right + ".md"))}
        with patch.object(board.subprocess, "check_output", side_effect=lambda cmd, **kw: data[cmd[-1]]), \
                patch.object(Path, "read_bytes", side_effect=AssertionError):
            self.assertTrue(board.historical_citation(child, source, pin, staged=True))
            data[":./_refactor/handoffs/" + right + ".md"] += b"!"
            self.assertFalse(board.historical_citation(child, source, pin, staged=True))

    def test_source_drift_still_propagates(self):
        left, right, _, pin, _, _ = next(row for row in self.rows
                                         if row[1] in board.dependencies(row[0], message(row[0]).body))
        child, source = message(left), message(right)
        posts = {left: child, right: source}
        links = {left: {right: pin}, right: {}}
        with patch.object(frontier.board_verify, "drift", return_value={right: ["changed.json"]}):
            self.assertIn("artifact drift changed.json", frontier.corrections(posts, links)[left])
        posts[right] = replace(source, body=source.body + "!")
        self.assertIn("check dependency", board_digest.review(posts)[left])
        self.assertTrue(any("review" in kind for _, kind, tag in board_digest.relations(posts) if tag == right))
