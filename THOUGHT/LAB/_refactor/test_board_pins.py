"""Portable evidence must work in the absence of any private attachments."""
import hashlib
import subprocess
import unittest
from unittest.mock import patch

if __package__:
    from . import board, board_verify as verify
else:
    import board
    import board_verify as verify


class PortablePins(unittest.TestCase):
    def test_reviewed_batch(self):
        rows = verify._portable_rows()
        self.assertEqual(len(rows), 79)
        self.assertEqual(sum(map(len, rows.values())), 268)
        expected = {}
        for pins in rows.values():
            for path, (commit, original, baseline) in pins.items():
                self.assertEqual(original, baseline)
                key = f"{commit}:THOUGHT/LAB/{path}"
                self.assertEqual(expected.setdefault(key, original), original)
        actual = subprocess.check_output(
            ["git", "cat-file", "--batch-check=%(objecttype) %(objectname)"],
            input="".join(key + "\n" for key in expected), text=True, cwd=verify.LAB)
        self.assertEqual(actual.splitlines(), ["blob " + oid for oid in expected.values()])

    def test_unreviewed_replacement(self):
        raw = (verify.LAB / verify.PORTABLE).read_bytes()
        body = b"".join(raw.splitlines(keepends=True)[2:])
        changed = hashlib.sha256(body).hexdigest().encode() + b"\n" + body
        self.assertTrue(verify._parse_attachments(changed))
        self.assertFalse(verify._reviewed_rows(changed))

    def test_exact_version_and_drift(self):
        rows = verify._portable_rows()
        tag, version = next(iter(rows))
        text = (verify.LAB / "_refactor" / "handoffs" / (tag + ".md")).read_text()
        msg = board.Message(*next(iter(board.posts(text))))
        self.assertEqual(msg.version, version)
        pins = {path: data[2] for path, data in rows[tag, version].items()}
        with patch.object(verify, "_local_rows", side_effect=AssertionError):
            self.assertEqual(verify.artifacts(msg.body, tag=tag), pins)
            self.assertFalse(verify.artifacts(msg.body + " edit", snapshot={}))
            self.assertFalse(verify.artifacts(msg.body, tag="OTHER-1", snapshot={}))
            with patch.object(verify, "CONTROLS", {tag: None}):
                self.assertFalse(verify.artifacts(msg.body))
            with patch.object(verify, "inventory", return_value=pins):
                self.assertEqual(verify.receipt(msg, {})["status"], "portable-artifacts-match")
            with patch.object(verify, "inventory", return_value={}):
                with self.assertRaisesRegex(ValueError, "Portable attached"):
                    verify.receipt(msg, {})
                with patch.object(verify, "_portable_rows", return_value=rows) as read:
                    self.assertIn(tag, verify.drift({tag: msg}, staged=True))
                    read.assert_called_once_with(True)
