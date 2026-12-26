"""The compatibility reader must still reject edits to the historical record."""

from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from _tools import anonymous_modes as modes


class AnonymousModes(unittest.TestCase):
    def test_complete_record_and_check_only(self):
        count, stages = modes.verify()
        self.assertEqual(count, 38)
        self.assertEqual(stages[0], ["source.py", "build"])
        self.assertEqual(stages[-1], ["plot.py"])
        with patch.object(subprocess, "run") as run:
            modes.replay(stages)
        self.assertEqual(run.call_count, 16)
        for call in run.call_args_list:
            self.assertEqual(call.args[0][-1], "--check")
            self.assertTrue(call.kwargs["check"])
            self.assertEqual(call.kwargs["cwd"], modes.ROOT)

    def test_reject_manifest_input_or_driver_drift(self):
        read = Path.read_bytes
        for name in ("phase.sha256", "PHASE.md", "phase.py", "score.json", "grade_initial.py",
                     "grade.py", "replay.sh", "base.py"):
            with self.subTest(name=name):
                def changed(p):
                    return read(p) + (b" " if p.name == name else b"")
                with patch.object(Path, "read_bytes", changed), self.assertRaises(ValueError):
                    modes.verify()

    def test_failed_stage_stops_replay(self):
        with patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "test")) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                modes.replay([["grade.py"], ["plot.py"]])
        run.assert_called_once()
