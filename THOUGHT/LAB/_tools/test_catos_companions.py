"""Keep historical CatOS failures distinct from passing companion proofs."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

from _lib import lean_replay
from _tools import catos_companions as companions, catos_replay as replay


def proof(version):
    _, _, name, files = replay.suite(version, replay.pins())
    return files[name].decode()


class Companions(unittest.TestCase):
    def test_only_reviewed_proof_bodies_change(self):
        helper = (companions.HERE / "det4.lean.inc").read_text(encoding="utf-8")
        for version, count in ((426, 2), (427, 5)):
            original = proof(version)
            source, _ = companions.companion(version, original)
            self.assertEqual(source.count(helper), 1)
            self.assertEqual(source.count("by decide +kernel"), count)
            self.assertNotRegex(source, r"(?m)^\s*bv_decide\b")
            original, n = re.subn(r"(?m)^  simp only \[det4,.*\]\n  bv_decide$", "<proof>", original)
            self.assertEqual(n, count)
            source, n = re.subn(r"(?ms)^  have allrows : .*?^  simpa only [^\n]+ using entry$",
                                "<proof>", source.replace(helper + "\n", ""))
            self.assertEqual(n, count)
            self.assertEqual(original, source)

    def test_v428_only_eight_warning_sites(self):
        original = proof(428)
        source, _ = companions.companion(428, original)
        lines = zip(original.splitlines(), source.splitlines(), strict=True)
        self.assertEqual([i for i, (a, b) in enumerate(lines, 1) if a != b],
                         [117, 118, 289, 292, 399, 401, 762, 885])
        self.assertNotIn("set_option linter", source)

    def test_drift_stops_before_compilation(self):
        with patch.object(lean_replay, "compile_source") as compiler:
            with self.assertRaisesRegex(ValueError, "original source"):
                companions.verify(426, (proof(426) + "\n").encode(), "lean")
            with self.assertRaisesRegex(ValueError, "No companion"):
                companions.verify(429, proof(429).encode(), "lean")
            data = proof(427).encode()
            swapped = [companions.HERE / "v427.json", companions.HERE / "v428.json"]
            with patch.object(companions, "local_path", side_effect=swapped):
                with self.assertRaisesRegex(ValueError, "companion source"):
                    companions.verify(427, data, "lean")
            compiler.assert_not_called()

    def test_exact_failure_is_required(self):
        query = "#print axioms one\n"
        out = "'one' depends on axioms: [one._native.bv_decide.ax_1_14]\n"
        spec = {"original_stdout_sha256": sha256(out.encode()).hexdigest()}
        for rc, stdout, stderr in [(1, out, ""), (0, out, "extra"), (0, out + "warning\n", ""),
                                   (0, out.replace("one._native.bv_decide.ax_1_14", "sorryAx"), "")]:
            proc = subprocess.CompletedProcess([], rc, stdout, stderr)
            with (self.subTest(proc=proc), patch.object(lean_replay, "compile_source", return_value=proc),
                  self.assertRaises(ValueError)):
                companions.original_rejection("lean", query, spec)
        proc = subprocess.CompletedProcess([], 0, out, "")
        with patch.object(lean_replay, "compile_source", return_value=proc):
            self.assertEqual(companions.original_rejection("lean", query, spec), out)
            with (patch.object(lean_replay, "checked_names", return_value=["one"]),
                  self.assertRaisesRegex(ValueError, "unexpectedly accepted")):
                companions.original_rejection("lean", query, spec)

    def test_hidden_axiom_or_type_change_fails_even_after_published_queries_pass(self):
        old = proof(426)
        source, spec = companions.companion(426, old)
        published = re.findall(r"^#print axioms (\w+)", source, re.MULTILINE)
        extra = [n for n in re.findall(r"^theorem (\w+)", source, re.MULTILINE) if n not in published]
        clean = "".join(f"'{n}' depends on axioms: [propext]\n" for n in published)
        full = clean + "".join(f"'{n}' depends on axioms: [propext]\n" for n in extra)
        spec["companion_stdout_sha256"] = sha256(clean.encode()).hexdigest()
        spec["theorem_types_sha256"] = sha256(b"original types").hexdigest()
        bad = full.replace("'tableDet_ok' depends on axioms: [propext]", "'tableDet_ok' depends on axioms: [sorryAx]")
        for output, error in ((bad, "sorryAx"), (clean, "declaration mismatch"), (full, "changes original")):
            results = [subprocess.CompletedProcess([], 0, text, "") for text in (clean, output)]
            with (self.subTest(error=error),
                  patch.object(companions, "companion", return_value=(source, spec)),
                  patch.object(companions, "original_rejection", return_value=""),
                  patch.object(lean_replay, "compile_source", side_effect=results),
                  patch.object(companions, "theorem_types", side_effect=["original types", "changed types"]),
                  self.assertRaisesRegex(ValueError, error)):
                companions.verify(426, old.encode(), "lean")

    def test_original_route_never_falls_back(self):
        with (patch.object(sys, "argv", ["catos_replay", "--lean", "426"]),
              patch.object(lean_replay, "compiler", return_value="lean"),
              patch.object(replay, "verify_lean", side_effect=ValueError("unapproved axiom")),
              patch.object(companions, "verify") as verify, redirect_stderr(io.StringIO()),
              self.assertRaisesRegex(SystemExit, "0/1")):
            replay.main()
        verify.assert_not_called()

    def test_failed_companion_cannot_count_as_original_success(self):
        out = io.StringIO()
        with (patch.object(sys, "argv", ["catos_replay", "--lean", "--companions", "428"]),
              patch.object(lean_replay, "compiler", return_value="lean"),
              patch.object(companions, "verify", side_effect=ValueError("changed diagnostics")),
              patch.object(replay, "verify_lean") as strict,
              redirect_stdout(out), redirect_stderr(io.StringIO()),
              self.assertRaisesRegex(SystemExit, "0/1")):
            replay.main()
        strict.assert_not_called()
        self.assertEqual(out.getvalue(), "")

    def test_only_selected_companions_and_no_partial_success(self):
        for fail in (True, False):
            out = io.StringIO()
            with (patch.object(sys, "argv", ["catos_replay", "--lean", "--companions", "426", "429"]),
                  patch.object(lean_replay, "compiler", return_value="lean"),
                  patch.object(companions, "verify", return_value=(8, "original FAIL | companion PASS")) as pair,
                  patch.object(replay, "verify_lean", return_value=2) as strict,
                  redirect_stdout(out), redirect_stderr(io.StringIO())):
                if fail:
                    strict.side_effect = ValueError("unexpected warning")
                    with self.assertRaisesRegex(SystemExit, "429"):
                        replay.main()
                    self.assertEqual(out.getvalue(), "")
                else:
                    replay.main()
                    self.assertIn("original FAIL | companion PASS", out.getvalue())
                    self.assertIn("originals passed 1/2, separate companions passed 1/1", out.getvalue())
                pair.assert_called_once_with(426, proof(426).encode(), "lean")
                self.assertEqual(strict.call_args.args[0], 429)
