"""Check evidence counts, changed measurements and broken parent links in memory.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh test_integrity.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import json
import unittest

from binding import HERE, FILES
from formalgen.diagnostics import audit_evidence_paths

FIRST = HERE/"evidence_span.json"
SECOND = HERE/"evidence_pivot.json"


class Evidence(unittest.TestCase):
    def setUp(self):
        self.files = {p: p.read_text(encoding="utf-8") for p in (FIRST, SECOND, *FILES)}

    def audit(self):
        def read(p):
            if p not in self.files:
                raise FileNotFoundError(p)
            return self.files[p]
        return audit_evidence_paths([p for p in (FIRST, SECOND) if p in self.files], read=read)

    def test_links_and_counts(self):
        a, b = [json.loads(self.files[p]) for p in (FIRST, SECOND)]
        self.assertEqual(a["receipt"]["receipt_hash"], b["formalgen_certification"]["upstream_receipt_hash"])
        self.assertEqual([e["excluded_from_credit"] for e in (a, b)], [[17], [17]])
        self.assertEqual(a["metrics"], dict(tables=32, inequalities=4096))
        self.assertEqual(b["metrics"], dict(reconstructions=32, linked=32))
        result = self.audit()
        self.assertEqual((result["verified_seals"], result["resolved_upstream"]), (2, 1))
        self.assertFalse(result["external_upstream"])

    def test_absent(self):
        self.files.pop(FIRST)
        r = self.audit()
        self.assertEqual(r["resolved_upstream"], 0)
        self.assertEqual(r["external_upstream"], [str(SECOND)])

    def test_measurement(self):
        v = json.loads(self.files[SECOND])
        v["connection"]["rows"][0]["output"]["radius"] = "777"
        self.files[SECOND] = json.dumps(v)
        self.assertTrue(self.audit()["invalid_receipts"])

    def test_source(self):
        v = json.loads(self.files[FIRST])
        v["sources"]["../one_digit/ProbeGame.lean"] = "0"*64
        self.files[FIRST] = json.dumps(v)
        self.assertTrue(self.audit()["invalid_receipts"])

    def test_invalid_parent(self):
        v = json.loads(self.files[SECOND])
        v["formalgen_certification"]["upstream_receipt_hash"] = "0"*64
        self.files[SECOND] = json.dumps(v)
        self.assertTrue(self.audit()["invalid_receipts"])


if __name__ == "__main__":
    unittest.main()
