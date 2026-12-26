"""Read-only pilot checks. No Antigravity session, hooks or test cards created."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import mock_open, patch

if __package__:
    from . import antigravity_board_read as hook
else:
    import antigravity_board_read as hook


LAB = Path(__file__).resolve().parents[1]
CARDS = LAB / "_refactor/handoffs"
ORIGINALS = sorted(set(hook.PINS) - {hook.CORRECTION})


def read(path, result):
    return {"hookEventName": "PostToolUse", "conversationId": "pilot",
            "toolCall": {"name": "read_file", "args": {"Path": str(path)}},
            "result": result, "cwd": str(LAB)}


def run(payload):
    command = [sys.executable, "-I", "-S", "-B", hook.__file__, "pilot", str(LAB)]
    proc = subprocess.run(command, input=payload, text=True, capture_output=True, check=True)
    if proc.stderr:
        raise AssertionError("Unexpected hook diagnostic")
    return json.loads(proc.stdout)


class ReadPilot(unittest.TestCase):
    def test_both_originals_and_numbered_partial_reads(self):
        for name in ORIGINALS:
            path = CARDS / name
            body = path.read_text(encoding="utf-8")
            partial = "Showing lines 4-4\n4: " + body.splitlines()[3]
            for source, result in ((path, body), (path.relative_to(LAB), partial)):
                event = read(source, result)
                answer = run(json.dumps(event))
                self.assertEqual(answer, {"overwriteResult": result + "\n\n" + hook.NOTE})
                self.assertEqual(answer["overwriteResult"].count(hook.NOTE), 1)
                event["result"] = answer["overwriteResult"]
                self.assertEqual(run(json.dumps(event)), {})

    def test_no_output_change_on_unmatched_events(self):
        original = CARDS / ORIGINALS[0]
        event = read(original, original.read_text(encoding="utf-8"))
        with patch.object(hook, "reviewed", side_effect=AssertionError("unexpected file lookup")):
            for change in ({"conversationId": "other"}, {"hookEventName": "PreToolUse"},
                           {"error": "read failed"}, {"result": ""},
                           {"toolCall": {"name": "run_command"}},
                           {"toolCall": {"name": "list_dir"}},
                           read(CARDS / hook.CORRECTION, "source"),
                           read(CARDS / "README.md", ORIGINALS[0]),
                           read(LAB / ORIGINALS[0], event["result"])):
                self.assertEqual(hook.response({**event, **change}, "pilot", str(LAB)), {})

    def test_changed_file_unpublished_source_and_diagnostic_are_silent(self):
        path = CARDS / ORIGINALS[0]
        event = read(path, path.read_text(encoding="utf-8"))
        with patch("builtins.open", mock_open(read_data=b"modified")):
            self.assertEqual(hook.response(event, "pilot", str(LAB)), {})
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "")):
            self.assertEqual(hook.response(event, "pilot", str(LAB)), {})
        self.assertEqual(run(json.dumps(read(path, "Failed to open " + path.name))), {})

    def test_invalid_inputs_fail_open(self):
        for value in ("not JSON", "pilot NEON-{", '["pilot", "NEON-"]',
                      '{"conversationId":"pilot","hookEventName":"PostToolUse","toolCall":"NEON-"}'):
            self.assertEqual(run(value), {})
