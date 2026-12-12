"""Adversarial checks for the Compass proof and data binding.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_verification
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: detect altered conclusions, inputs and claims
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite translation audit
"""
from dataclasses import replace
import json
import subprocess
import unittest

from fixture import EXP, HERE, check_case, check_encoding, encode_choices, rows
from verify import FILES, digest, find_lean_binary, mechanism_from_json
from formalgen import (assemble_domain_chain_proof, audit_lean_certificate,
                       extract_locked_skeleton, verify_repair_preserves_lock)
from formalgen.schema import sha256_record


class ProofTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.direct = (HERE / "Compass.lean").read_text()
        cls.finite = (HERE / "Sweep.lean").read_text()
        cls.report = json.loads((EXP / "results.json").read_bytes())

    def test_false_conclusion_rejected(self):
        changed = self.direct.replace("same m x b e = false := by",
                                      "same m x b e = true := by")
        self.assertNotEqual(self.direct, changed)
        self.assertFalse(verify_repair_preserves_lock(self.direct, changed)[0])
        lean = find_lean_binary()
        self.assertTrue(lean)
        proc = subprocess.run([lean, "--stdin"], input=changed, text=True,
                              capture_output=True, timeout=30)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("error", proc.stdout + proc.stderr)

    def test_proof_bypass_rejected(self):
        bad = self.finite.replace("  decide +kernel", "  native_decide", 1)
        self.assertTrue(verify_repair_preserves_lock(self.finite, bad)[0])
        self.assertTrue(audit_lean_certificate(bad))

    def test_changed_reply(self):
        data = rows()
        data[47]["measured"][0] = 0
        with self.assertRaisesRegex(ValueError, "Mismatched right"):
            check_case(data[47], self.direct)
        with self.assertRaisesRegex(ValueError, "Lean inputs"):
            check_encoding(data, self.report, self.finite)

    def test_changed_choice(self):
        data = rows()
        data[47]["learned_choices"]["2"][2] = [0]
        with self.assertRaisesRegex(ValueError, "Lean inputs"):
            check_encoding(data, self.report, self.finite)
        with self.assertRaisesRegex(ValueError, "duplicate tie"):
            encode_choices([[1, 1]]*6, 4)

    def test_changed_training_count(self):
        altered = json.loads(json.dumps(self.report))
        next(row for row in altered["source_counts"] if len(row) == 6)[-2] += 1
        with self.assertRaisesRegex(ValueError, "Lean scores"):
            check_encoding(rows(), altered, self.finite)

    def test_inconsistent_domains(self):
        first, second = map(mechanism_from_json, FILES)
        family = second.object_map()[second.entry_object]
        bound = replace(family.fields[0], lower=48.0, upper=48.0)
        impossible = replace(family, fields=(bound, *family.fields[1:]), witness=None)
        bad = replace(second, objects=(impossible, second.object_map()[second.exit_object]))
        with self.assertRaisesRegex(ValueError, "feasibility"):
            assemble_domain_chain_proof([first, bad])

    def test_evidence_chain_and_direct_proof_hashes(self):
        parent = ""
        for name, source in (("restrict", "Compass.lean"), ("certify", "Sweep.lean")):
            payload = json.loads((HERE / f"evidence_{name}.json").read_bytes())
            seal = payload.pop("formalgen_certification")
            receipt = payload.pop("receipt")
            self.assertEqual(receipt["post_sha256"], sha256_record(payload))
            self.assertEqual(seal["upstream_receipt_hash"], parent)
            self.assertEqual(receipt["parent_receipt_hash"], seal["mechanism_receipt_hash"])
            self.assertEqual(payload["proof"]["sha256"], digest(HERE / source))
            self.assertEqual(payload["proof"]["lean_lock_sha256"],
                             extract_locked_skeleton((HERE / source).read_text())[1])
            parent = receipt["receipt_hash"]
            payload["proof"]["sha256"] = "0"*64
            self.assertNotEqual(receipt["post_sha256"], sha256_record(payload))


if __name__ == "__main__":
    unittest.main()
