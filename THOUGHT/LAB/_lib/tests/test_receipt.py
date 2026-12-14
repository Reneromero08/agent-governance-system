"""Regression vectors captured before the Lab receipt loader refactor."""
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from _lib import receipt
from CAT_CAS._lib import evidence_custody, holo_schema


class ReceiptTests(unittest.TestCase):
    def test_existing_seals_and_tampering(self):
        data = {"z": "caf\u00e9", "a": [1, True, {"b": -0.0, "a": None}]}
        h = "a" * 64
        record = receipt.build_receipt("tape", "test", h, h, metadata=data)
        self.assertEqual(record["receipt_hash"],
                         "f87037c7f6736c0ef1d0e10b6f98053933f06289519a4ee04c242e18c7f333f9")
        self.assertEqual(receipt.verify_receipt(record), [])
        self.assertEqual(holo_schema.compute_object_digest(data),
                         "6cb95472afac8d6d80b171dbd1971dc83a65fb00047ec21bd223de86c84e9bca")
        payload = {k: v for k, v in record.items() if k != "receipt_hash"}
        self.assertEqual(holo_schema.compute_object_digest(payload), record["receipt_hash"])
        self.assertEqual(holo_schema.compute_step_digest(payload), record["receipt_hash"])
        record["operation"] = "edited"
        self.assertIn("R2: receipt_hash mismatch", receipt.verify_receipt(record))

    def test_nonfinite_metadata(self):
        h = "b" * 64
        for number in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                receipt.build_receipt("tape", "test", h, h, metadata={"n": number})
            record = receipt.build_receipt("tape", "test", h, h)
            record["metadata"]["n"] = number
            with self.assertRaises(ValueError):
                receipt.verify_receipt(record)

    def test_custody_delegates_to_package(self):
        root = Path(__file__).parent
        with patch.object(evidence_custody, "verify_manifest", return_value=["test"]) as verify:
            self.assertEqual(receipt.verify_custody_manifest(root, {}), ["test"])
            verify.assert_called_once_with(root, {})

    def test_isolated_file_load(self):
        # FormalGen and Turbo Swarm load this file outside a package.
        code = """
import runpy, sys
from pathlib import Path
before = sys.path.copy()
module = runpy.run_path(sys.argv[1])
assert 'cat_cas_evidence_custody' not in sys.modules
assert 'CAT_CAS._lib.evidence_custody' not in sys.modules
assert module['verify_custody_manifest'](Path('.'), {})[0].startswith('E_MANIFEST_EMPTY')
assert 'CAT_CAS._lib.evidence_custody' in sys.modules
assert sys.path == before
"""
        subprocess.run([sys.executable, "-IB", "-c", code, receipt.__file__], check=True)
