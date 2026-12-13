"""Exercise failures in the equation, dependency and evidence checks without modifying any artifacts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certify200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from dataclasses import replace
from fractions import Fraction as Q
import json
import unittest

from contrast200 import FILES, HERE, STEP, expected, panel, wire
from formalgen import (assemble_domain_chain_proof, audit_evidence_file,
                       verify_repair_preserves_lock)
from formalgen.loader import mechanism_from_json


class PrimeEquations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mechanisms = [mechanism_from_json(p) for p in FILES]
        cls.src = next(panel())[2]

    def test_guard_inputs(self):
        for p in (dict(self.src, u35=self.src["u25"], v35=self.src["v25"]),
                  dict(self.src, u40=self.src["u25"])):
            with self.assertRaisesRegex(ValueError, "division by zero"):
                assemble_domain_chain_proof(self.mechanisms, initial_state=wire(p))

    def test_uncomputed_step(self):
        a, b = self.mechanisms
        prose = replace(b.morphisms[0], law_expr="Estimate all weights")
        partial = assemble_domain_chain_proof([a, replace(b, morphisms=(prose,))])
        self.assertTrue(partial.opaque_laws)
        self.assertNotEqual(partial.scope, "equation_witness")

    def test_shift_and_binding(self):
        original = assemble_domain_chain_proof(self.mechanisms)
        other = dict(self.src, w35=self.src["w35"]+STEP)
        shifted = assemble_domain_chain_proof(self.mechanisms, initial_state=wire(other))
        self.assertNotEqual(original.bound_certificate_sha256, shifted.bound_certificate_sha256)
        m, a = expected(self.src)
        _, b = expected(other)
        self.assertEqual(a["single41"], b["single41"])
        self.assertGreater(abs(a["joint43"]-b["joint43"]), Q(1,10))
        self.assertEqual(shifted.exact_states[-1], wire(b))
        self.assertEqual(original.exact_states[1], wire(m))

    def test_lean_statement_lock(self):
        s = (HERE/"Contrast.lean").read_text()
        changed = s.replace("= -c*delta", "= c*delta")
        self.assertNotEqual(s, changed)
        self.assertFalse(verify_repair_preserves_lock(s, changed)[0])

    def test_changed_evidence(self):
        path = HERE/"evidence_inversion.json"
        self.assertFalse(audit_evidence_file(path))
        for field in ("output", "parent", "test"):
            data = json.loads(path.read_bytes())
            if field == "output":
                data["connection"]["rows"][0]["original"]["output"]["joint43"] = "0"
            if field == "parent":
                data["formalgen_certification"]["upstream_receipt_hash"] = "0"*64
            if field == "test":
                data["formalgen_certification"]["numerical_results"][0]["actual"] += 1
            self.assertTrue(audit_evidence_file(path, read=lambda p: json.dumps(data)
                            if p == path else p.read_text()))


if __name__ == "__main__":
    unittest.main()
