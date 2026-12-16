"""Exercise checkpoint reads and private receipts without writing to the Lab."""
from contextlib import redirect_stderr, redirect_stdout
import io
import sqlite3
import unittest
from unittest.mock import patch

if __package__:
    from . import board
else:
    import board


def note(tag, state="Replayed", parent="", lanes="A", recipient="Atlas"):
    route = " · ".join(f"`{lane}`" for lane in lanes)
    reply = f"**Reply to** {parent}\n" if parent else ""
    return (f"## 2026-12-14 | {tag} · Title {tag.split('-')[1]}\n"
            f"**For** {route}\n**From** Reader\n**To** {recipient}\n"
            f"**State** {state}\n{reply}\nEvidence for {tag}\n\n")


class Checkpoints(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(board, "markdown_mode", return_value=False))
        self.text = (note("C-03", "Done", "B-02", "AB") +
                     note("B-02", "Request", "A-01") + note("A-01", lanes="AB"))
        # A keeper connection lets separate CLI calls share only this test's database.
        uri = f"file:inbox{id(self)}?mode=memory&cache=shared"
        self.addCleanup(sqlite3.connect(uri, uri=True).close)
        self.enterContext(patch.object(board, "receipt_db", lambda write: sqlite3.connect(uri, uri=True)))

    def run_board(self, *args):
        output = io.StringIO()
        with patch.object(board, "read", return_value=self.text), \
                patch("sys.argv", ["board.py", *args]), redirect_stdout(output), \
                redirect_stderr(io.StringIO()):
            board.main()
        return output.getvalue()

    def test_union_thread_and_single_card(self):
        args = ("--lane", "A", "--lane", "B")
        self.assertEqual(self.run_board(*args), "C-03 Done +2 · Title 03\n")
        self.assertEqual(len(self.run_board(*args, "--all").splitlines()), 3)
        self.assertEqual(self.run_board("--one", "B-02").strip(), note("B-02", "Request", "A-01").strip())
        self.assertEqual(self.run_board("--thread", "C-03"), self.run_board("A-01"))
        self.assertNotIn("Evidence for A-01", self.run_board("B-02"))

    def test_lane_preview_points_to_newer_cross_lane_replies_without_leaking_text(self):
        self.text = note("D-04", parent="C-03", lanes="Z") + self.text
        preview = self.run_board("--lane", "A")
        self.assertIn("C-03 Done +2 [1 newer via --thread]", preview)
        self.assertNotIn("D-04", preview)
        self.assertNotIn("newer", self.run_board("--lane", "A", "--lane", "Z"))
        self.assertIn("D-04", self.run_board("--thread", "C-03"))
        self.assertNotIn("D-04", self.run_board("--lane", "A", "--inbox", "Ada"))

    def test_alerts_include_direct_replies_mentions_and_lane_help_only_once(self):
        self.text = (note("M-06", lanes="Z", recipient="Ada and Atlas") +
                     note("D-05", parent="A-01", lanes="Z") +
                     note("ASK-04", "Request", lanes="A", recipient="Ada") +
                     note("BLOCK-03", "Blocked", lanes="A") +
                     note("X-02", lanes="A", recipient="Adaline").replace("Evidence", "Ada") +
                     note("A-01", recipient="Ada").replace("From** Reader", "From** Ada"))
        args = ("--inbox", "test", "--alerts", "Ada", "--lane", "A")
        page = self.run_board(*args)
        self.assertEqual([line.split()[0] for line in page.splitlines()[:-1]],
                         ["ASK-04", "BLOCK-03", "M-06", "D-05"])
        self.run_board(*args, "--seen", page.split()[-1])
        self.assertEqual(self.run_board(*args), "No updates.\n")
        self.assertIn("2 unread", self.run_board("--inbox", "test"))

    def test_follow_descendants_and_exclude_original_and_siblings(self):
        self.text = note("OTHER-04", parent="A-01") + self.text
        args = ("--inbox", "Ada", "--follow", "B-02")
        page = self.run_board(*args)
        self.assertIn("1 unread", page)
        self.assertIn("C-03", page)
        self.assertIn("3 unread", self.run_board(*args, "--follow", "A-01"))
        with self.assertRaises(SystemExit):
            self.run_board(*args, "--follow", "UNKNOWN-12")

    def test_wait_is_bounded_scoped_read_only_and_quiet_on_timeout(self):
        args = ("--inbox", "Ada", "--alerts", "Ada")
        with patch.object(board, "wait_for_updates", side_effect=lambda _, check: check()):
            self.assertEqual(self.run_board(*args, "--wait", "1"), "")
            self.text = note("NEW-04", recipient="Ada") + self.text
            page = self.run_board(*args, "--wait", "1")
            self.assertEqual(page, self.run_board(*args))
            self.assertIn("NEW-04", page)
        for flags in [("--wait", "1"), ("--inbox", "Ada", "--wait", "1"),
                      (*args, "--wait", "0"), (*args, "--wait", "3601"),
                      (*args, "--wait", "1", "--seen", page.split()[-1])]:
            with self.assertRaises(SystemExit):
                self.run_board(*flags)

    def test_historical_batch_respects_byte_lengths_and_excludes_readme(self):
        tree = (b"100644 blob a\tcards/A-01.md\0" b"100644 blob b\tcards/README.md\0"
                b"100644 blob c\tcards/C-03.md\0")
        first = note("A-01").encode()
        last = note("C-03").strip().encode()
        batch = (f"a blob {len(first)}\n".encode() + first + b"\n" +
                 f"c blob {len(last)}\n".encode() + last + b"\n")
        with patch.object(board.subprocess, "check_output", side_effect=[tree, batch]) as git:
            self.assertEqual(list(board.previous_cards("HEAD")), [first.decode(), last.decode()])
            self.assertEqual(git.call_args.kwargs["input"], b"a\nc\n")

    def test_check_detects_parent_present_only_in_working_directory(self):
        index = (b"100644 a 0\tHORMIGUA_MESSAGE_BOARD.md\0"
                 b"100644 b 0\t_refactor/handoffs/C-03.md\0")
        folders = b"A/readme.md\0B/readme.md\0"
        self.assertFalse(list(board.check_threads(self.text)))
        with patch.object(board.subprocess, "check_output", side_effect=[folders, index, folders]), \
                patch.object(board, "blobs", return_value=["# Lab", note("C-03", "Done", "B-02")]), \
                patch("argparse.ArgumentParser.error", side_effect=SystemExit) as error:
            with self.assertRaises(SystemExit):
                self.run_board("--check")
            self.assertIn("Git index: C-03 replies to missing post B-02", error.call_args.args[0])

    def test_hook_checks_only_index_and_rejects_missing_parent(self):
        with patch.object(board, "read", side_effect=AssertionError("opened a draft")), \
                patch.object(board, "staged_board", return_value=self.text) as staged, \
                patch.object(board.subprocess, "check_output", return_value=b"A/x\0B/x\0"), \
                patch("sys.argv", ["board.py", "--check-staged"]), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            board.main()
            staged.return_value = note("C-03", "Done", "B-02")
            with self.assertRaises(SystemExit) as failure:
                board.main()
            self.assertNotEqual(failure.exception.code, 0)
            self.assertIn("C-03 replies to missing post B-02", errors.getvalue())

    def test_impact_prioritizes_requests_only_within_most_specific_lane(self):
        from pathlib import Path
        self.text += note("ASK-04", "Request", lanes="B") + note("GEN-05", "Blocked", lanes="A")
        with patch.object(board, "read", return_value=self.text), patch.object(board, "markdown_mode", return_value=False):
            line = board.hint([Path("A/B/code.py")])
            self.assertIn("--one ASK-04", line)
            self.assertNotIn("Evidence", line)

    def test_requests_and_blocks_get_priority_with_bounded_preview(self):
        self.text = note("LONG-04").replace("Title", "x" * 500) + self.text
        self.text += note("ASK-05", "Request", recipient="Neon") + note("WAIT-06", "Blocked")
        self.text += note("ASK-07", "Request", "ASK-05") + note("NEW-08")
        lines = self.run_board().splitlines()
        self.assertEqual([line.split()[0] for line in lines[:3]], ["ASK-05", "WAIT-06", "ASK-07"])
        self.assertEqual(lines[-1], "+1 more · --all")
        self.assertLessEqual(max(map(len, lines)), 112)
        self.assertNotIn("Evidence", "".join(lines))
        self.assertIn("Done reply", self.run_board("--requests", "--to", "ATLAS"))
        self.assertIn("ASK-05", self.run_board("--requests", "--to", "neon"))
        self.assertNotIn("B-02", self.run_board("--requests", "--to", "neon"))

    def test_read_is_repeatable_receipts_are_per_reader_and_version(self):
        args = ("--inbox", "Ada", "--lane", "A", "--limit", "1")
        first = self.run_board(*args)
        self.assertEqual(self.run_board(*args), first)
        self.assertIn("3 unread", first)
        code = first.split()[-1]
        self.assertIn("2 remaining", self.run_board(*args, "--seen", code))
        with self.assertRaises(SystemExit):
            self.run_board(*args, "--seen", code)
        self.assertNotIn("C-03", self.run_board("--inbox", "Ada", "--lane", "B"))
        self.assertIn("C-03", self.run_board("--inbox", "Lin", "--lane", "B"))
        self.assertIn("B-02", self.run_board(*args))
        self.text = self.text.replace("Evidence for C", "Correction for C")
        self.assertEqual(self.run_board(*args).splitlines()[0], first.splitlines()[0])
        self.assertIn("3 unread", self.run_board(*args))
        self.assertNotEqual(code, self.run_board(*args).split()[-1])

    def test_changed_page_cannot_consume_a_new_reply_or_an_edit(self):
        args = ("--inbox", "Ada")
        code = self.run_board(*args).split()[-1]
        self.text = self.text.replace("Evidence", "New evidence")
        with self.assertRaises(SystemExit):
            self.run_board(*args, "--seen", code)
        current = self.run_board(*args).split()[-1]
        self.text = note("D-04", "Lead", "C-03") + self.text
        with self.assertRaises(SystemExit):
            self.run_board(*args, "--seen", current)
        self.assertIn("4 unread", self.run_board(*args))
        self.run_board(*args, "--seen", self.run_board(*args).split()[-1])
        self.assertEqual(self.run_board(*args), "No updates.\n")
        self.assertIn("Request", self.run_board("--requests"))

    def test_invalid_identity_routes_and_state(self):
        for args in [("--inbox", "../bad"), ("--seen", "x"), ("--inbox", "Ada", "--all"),
                     ("--limit", "0"), ("--one",)]:
            with self.assertRaises(SystemExit):
                self.run_board(*args)
        with self.assertRaisesRegex(ValueError, "State"):
            board.card("A-01.md", note("A-01", "Dnoe"))
        for bad in [note("D-04", parent="X-00"), note("A-01"), note("D-04", parent="D-04")]:
            with patch.object(self, "text", self.text + bad), self.assertRaises(SystemExit):
                self.run_board("--inbox", "Ada")


if __name__ == "__main__":
    unittest.main()
