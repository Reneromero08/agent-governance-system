"""The maintenance route must never call a CatOS writer or accept a partial check."""
from contextlib import redirect_stderr, redirect_stdout
import io
import subprocess
import sys
import unittest
from unittest.mock import patch

from _lib import lean_replay
from _tools import catos_replay as replay


class LeanChecks(unittest.TestCase):
    def test_multiline_and_no_axioms(self):
        source = "#print axioms one\n#print axioms two\n"
        text = ("'A.one' depends on axioms: [propext,\n  Quot.sound]\n"
                "'A.two' does not depend on any axioms\n")
        proc = subprocess.CompletedProcess([], 0, text, "")
        self.assertEqual(lean_replay.checked_names(source, proc), ["A.one", "A.two"])

    def test_incomplete_or_unsafe_output(self):
        source = "#print axioms one\n#print axioms two\n"
        line = "'A.one' depends on axioms: [propext]\n"
        good = line + line.replace("one", "two")
        for rc, out, err in ((1, good, ""), (0, good, "warning"), (0, line, ""),
                             (0, line * 2, ""), (0, good + "warning: message\n", ""),
                             (0, good.replace("two", "three"), ""),
                             (0, good.replace("propext", "sorryAx"), ""),
                             (0, good.replace("propext", "unapproved"), "")):
            with self.subTest(output=out, code=rc, stderr=err), self.assertRaises(ValueError):
                lean_replay.checked_names(source, subprocess.CompletedProcess([], rc, out, err))

    def test_wrong_toolchain(self):
        with patch("FORMALGEN.formalgen.lean_certifier.pinned_lean_version", return_value="4.35.0"):
            with self.assertRaises(ValueError):
                lean_replay.compiler("4.37.1")


class CatOSReplay(unittest.TestCase):
    def test_all_reviewed_inputs(self):
        pins = replay.pins()
        seen = {replay.HARNESS}
        replay.read_checked(replay.LAB / replay.HARNESS, pins[replay.HARNESS])
        for version in replay.VERSIONS:
            *_, files = replay.suite(version, pins)
            seen.update(files)
        self.assertEqual(len(seen), 65)
        self.assertEqual(seen, set(pins))

    def test_pins_fail_before_execution(self):
        pins = replay.pins()
        name = next(k for k in pins if "_v444" in k and k.endswith(".py"))
        pins[name] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Changed CatOS"):
            replay.suite(444, pins)
        with self.assertRaises(ValueError):
            replay.bridge_build(replay.LAB)
        with self.assertRaises(ValueError):
            replay.bridge_build(None)

    def test_nonzero_counter_and_missing_theorem(self):
        _, record, proof, files = replay.suite(446, replay.pins())
        part = record["part4_lean_4371_verification"]
        part["theorem_count"] = 9
        with self.assertRaisesRegex(ValueError, "Lean receipt"):
            replay.check_record(record, proof, files[proof])
        part["theorem_count"] = 10
        record["part2_ddim_hypercube_ca"]["ca_3d_spacetime_live_checks"][0]["errors"] = 1
        with self.assertRaisesRegex(ValueError, "Nonzero"):
            replay.check_record(record, proof, files[proof])

    def test_measurements_skip_main_and_detect_drift(self):
        pins = replay.pins()
        driver, record, _, _ = replay.suite(444, pins)
        module = {"main": self.fail, "h2": type("Harness", (), {"__file__": replay.LAB / replay.HARNESS})}
        first, second = replay.CALLBACKS[444]
        module[first] = lambda: record["part1_telescoping_all_r_protocols"]
        module[second] = lambda: record["part2_s5_spectral_and_nuclear_audit"]
        with patch.object(replay.runpy, "run_path", return_value=module):
            self.assertEqual(replay.measurements(444, driver, record, pins), 2)
            module[second] = lambda: {}
            with self.assertRaisesRegex(ValueError, "measurement mismatch"):
                replay.measurements(444, driver, record, pins)

    def test_no_success_before_last_check(self):
        stdout = io.StringIO()
        with (patch.object(sys, "argv", ["catos_replay", "443", "444", "--measurements"]),
              patch.object(lean_replay, "compiler", return_value="lean"),
              patch.object(replay, "verify_lean", side_effect=[10, ValueError("drift")]),
              patch.object(replay, "measurements", return_value=3) as measure,
              redirect_stdout(stdout), redirect_stderr(io.StringIO()),
              self.assertRaisesRegex(SystemExit, "444")):
            replay.main()
        measure.assert_called_once()
        self.assertEqual(stdout.getvalue(), "")
