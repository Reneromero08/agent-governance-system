"""Verify the linked evidence and challenge its dependency on the complete parent.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_integrity.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import json
import unittest

from bridge import HERE, FILES
from formalgen.diagnostics import audit_evidence_paths

FIRST = HERE/"evidence_gram.json"
SECOND = HERE/"evidence_inverse.json"


class Custody(unittest.TestCase):
    def setUp(self):
        self.files = {p: p.read_text(encoding="utf-8") for p in (FIRST, SECOND, *FILES)}

    def audit(self):
        def read(path):
            if path not in self.files:
                raise FileNotFoundError(path)
            return self.files[path]
        return audit_evidence_paths([p for p in (FIRST, SECOND) if p in self.files], read=read)

    def test_link(self):
        parent, child = (json.loads(self.files[p]) for p in (FIRST, SECOND))
        self.assertEqual(parent["receipt"]["receipt_hash"],
                         child["formalgen_certification"]["upstream_receipt_hash"])
        result = self.audit()
        self.assertEqual(result["verified_seals"], 2)
        self.assertEqual(result["resolved_upstream"], 1)
        self.assertFalse(result["external_upstream"])

    def test_absent_parent(self):
        self.files.pop(FIRST)
        result = self.audit()
        self.assertEqual(result["resolved_upstream"], 0)
        self.assertEqual(result["external_upstream"], [str(SECOND)])

    def test_changed_parent(self):
        data = json.loads(self.files[FIRST])
        data["metrics"]["positive_designs"] += 1
        self.files[FIRST] = json.dumps(data)
        result = self.audit()
        self.assertTrue(result["invalid_receipts"])
        self.assertEqual(result["external_upstream"], [str(SECOND)])

    def test_invalid_child_link(self):
        data = json.loads(self.files[SECOND])
        data["formalgen_certification"]["upstream_receipt_hash"] = "0"*64
        self.files[SECOND] = json.dumps(data)
        result = self.audit()
        self.assertTrue(result["invalid_receipts"])
        self.assertEqual(result["resolved_upstream"], 0)


if __name__ == "__main__":
    unittest.main()
