import ast
import subprocess
import sys
import unittest
from unittest.mock import patch

from _lib import lean_replay, verification
from _lib.experiments import decode, inputs
from _tools import lab_inventory, proof_replay as proof


class ProofTests(unittest.TestCase):
    def test_history_is_explicit_and_cannot_certify_a_changed_checkout(self):
        results = [dict(names=list(range(n)), axioms=list(range(n))) for n in (88, 92, 96)]
        with patch.object(proof, "inputs", side_effect=ValueError("Changed input")) as live, \
                patch.object(lean_replay, "compiler", return_value="lean"), \
                patch.object(verification, "reports", side_effect=results) as reports:
            with self.assertRaisesRegex(ValueError, "Changed input"):
                proof.verify("eigen")
            reports.assert_not_called()
            result = proof.verify("eigen-history")
        live.assert_called_once_with(proof.LAB, proof.EIGEN)
        self.assertEqual(result["lane"], "eigen-history")
        self.assertIs(result["checkout_verified"], False)
        self.assertEqual((result["historical"]["commit"], result["commit"]), (proof.PHASE29, proof.PHASE31))
        self.assertEqual([c.kwargs["expected"] for c in reports.call_args_list], [88, 92, 96])

    def test_history_rejects_an_unverified_git_blob_before_compiling(self):
        with patch.object(proof.history.subprocess, "check_output", return_value=b"wrong"), \
                patch.object(lean_replay, "compiler") as compiler:
            with self.assertRaisesRegex(ValueError, "historical source drift at " + proof.PHASE31):
                proof.verify("eigen-history")
            compiler.assert_not_called()

    def test_boundary_history_requires_all_exact_pins_and_retains_all_reports(self):
        current = inputs(proof.LAB, proof.EIGEN)[proof.BOUNDARY]
        first = dict(names=list(range(88)), axioms=list(range(88)))
        middle = dict(names=list(range(92)), axioms=list(range(92)))
        latest = dict(names=list(range(96)), axioms=list(range(96)))
        with patch.object(verification, "reports", side_effect=[first, middle, latest]) as check:
            result = proof.eigen_reports("lean", current)
            self.assertEqual([c.kwargs["expected"] for c in check.call_args_list], [88, 92, 96])
            self.assertEqual(result["historical"]["commit"], proof.PHASE29)
            self.assertEqual(result["names"], latest["names"])
            self.assertEqual(result["intermediate"], [dict(commit=proof.PHASE30, **middle)])
        for i in (87, 91):
            mismatched = {**latest, "axioms": latest["axioms"].copy()}
            mismatched["axioms"][i] = -1
            with patch.object(verification, "reports", side_effect=[first, middle, mismatched]):
                with self.assertRaisesRegex(ValueError, "original axioms"):
                    proof.eigen_reports("lean", current)
        for key in ("names", "axioms"):
            bad = dict(latest, **{key: list(reversed(latest[key]))})
            with patch.object(verification, "reports", side_effect=[first, middle, bad]):
                with self.assertRaisesRegex(ValueError, "original " + key):
                    proof.eigen_reports("lean", current)
        with patch.object(verification, "reports") as compile_reports:
            with self.assertRaisesRegex(ValueError, "live source drift"):
                proof.eigen_reports("lean", current + b" ")
            with patch.object(proof.history.subprocess, "check_output", return_value=current):
                with self.assertRaisesRegex(ValueError, "historical source drift"):
                    proof.eigen_reports("lean", current)
            compile_reports.assert_not_called()

    def test_wrapped_lines_must_be_checked_in_full(self):
        data = b"#print axioms Result\n"
        head = "'Result' depends on axioms: [propext,"
        for tail in (" Quot.sound]", " sorryAx]", " bad]", "", " Quot.sound]\nwarning: extra"):
            result = subprocess.CompletedProcess([], 0, head + "\n" + tail + "\n", "")
            with patch.object(lean_replay, "compile_source", return_value=result):
                if tail == " Quot.sound]":
                    out = verification.reports("lean", data, expected=1, historical_lines=[head])
                    self.assertEqual(out["axioms"], [head + tail])
                    self.assertEqual(out["wrapped"], 1)
                    with self.assertRaises(ValueError):
                        verification.reports("lean", data, expected=1, historical_lines=["'Result'"])
                else:
                    with self.assertRaises(ValueError):
                        verification.reports("lean", data, expected=1, historical_lines=[head])

    def test_optimized_python_cannot_claim_success(self):
        proc = subprocess.run([sys.executable, "-B", "-O", "-m", "_tools.proof_replay", "qcat"],
                              cwd=proof.LAB, capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("requires assertions", proc.stderr)
        self.assertFalse(proc.stdout)

    def test_qcat_record_and_drift(self):
        data = inputs(proof.LAB, proof.QCAT)
        record = decode(data[proof.RESULT])["part4_lean_4371_verification"]
        def check(r):
            verification.check_record(data[proof.PROOF], "THOUGHT/LAB/" + proof.PROOF, r, 10)
        check(record)
        for key, bad in [("exit_code", False), ("has_sorryAx", True), ("theorem_count", 9),
                         ("lean_sha256", "0" * 64), ("lines", 0), ("has_warnings_or_errors", True)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**record, key: bad})
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            proof.qcat_blocks(b"raise RuntimeError()", {})

    def test_proof_audit_locates_machine_path_and_parser(self):
        source = inputs(proof.LAB, proof.QCAT)[proof.SUITE]
        sites = list(lab_inventory.proofs(proof.SUITE, ast.parse(source), {}))
        self.assertEqual({s["kind"] for s in sites}, {"local Lean path", "local report parsing"})
        self.assertEqual({s["assertions"] for s in sites}, {19})

    def test_waves_cannot_borrow_each_others_receipts(self):
        first = inputs(proof.LAB, proof.QCAT)
        second = inputs(proof.LAB, proof.QCAT2)
        name, = [p for p in second if p.endswith(".lean")]
        record = decode(second[proof.SECOND + "_results.json"])["part4_lean_4371_verification"]
        verification.check_record(second[name], "THOUGHT/LAB/" + name, record, 10)
        with self.assertRaises(ValueError):
            verification.check_record(first[proof.PROOF], "THOUGHT/LAB/" + name, record, 10)
