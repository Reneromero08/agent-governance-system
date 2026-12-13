"""Test provenance failures, blinded twins and the limit of the one-button diagnostic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
"""
from itertools import combinations
from pathlib import Path
import unittest
from unittest.mock import patch

from shared import HOME, digest, read
from commission import PROPOSALS
from diagnostic import features, load
from editor import transform
from ledger import residual, span
from panels import prepare, public
from proof import SCORES, certify
from propose import FORECAST, validate


def circuit_widths(response):
    # A second, direct enumeration for small counterexamples only.
    return sorted(k for k in range(1, 1+len(response))
                  for subset in combinations(range(len(response)), k)
                  if not residual(response, subset))


def drop_classes(r):
    # Exploratory, outside the fitted policy. Two coordinates on the
    # two-dimensional kernel coincide when deleting both loses rank.
    d = span(r)
    return sorted({tuple(j for j in range(len(r)) if j == i or
                         span([v for k, v in enumerate(r) if k not in (i, j)]) < d)
                   for i in range(len(r))})


class Diagnosis(unittest.TestCase):
    def test_pins(self):
        raw = (HOME/"diagnosis.holo").read_bytes()
        self.assertIn("probe", load(raw, digest(raw)))
        with self.assertRaises(ValueError):
            load(raw+b" ", digest(raw))
        with self.assertRaises(ValueError):
            read("scores.json", "0"*64)

    def test_statement_change(self):
        raw = (HOME/"Omission.lean").read_text()
        with self.assertRaisesRegex(ValueError, "Changed theorem"):
            certify(raw.replace("\u2264 limit", "< limit"))

    def test_observation_binding(self):
        from bind import FILES
        from formalgen import assemble_domain_chain_proof
        from formalgen.loader import mechanism_from_json
        models = [mechanism_from_json(path) for path in FILES]
        chain = assemble_domain_chain_proof(models)
        self.assertEqual(chain.scope, "equation_witness")
        self.assertEqual([v["theorem"] for v in chain.observations],
                         ["Diagnosis.omission", "Diagnosis.width"])
        original = Path.read_bytes
        for name in ("diagnosis.holo", "forecasts.json", "scores.json", "sham.holo",
                     "evidence_compass_width.json"):
            def changed(path):
                return original(path) + (b" " if path == HOME/name else b"")
            with self.subTest(name=name), patch.object(Path, "read_bytes", changed):
                with self.assertRaisesRegex(ValueError, "Changed Compass artifact"):
                    assemble_domain_chain_proof(models)

    def test_hidden_fields(self):
        with self.assertRaisesRegex(ValueError, "Unexpected diagnostic"):
            features(dict(lines=4, response=[1, 2, 3], sealed=True), [[0]]*16)

    def test_membership_survives_basis_edits(self):
        obs = dict(lines=5, response=[1, 2, 4, 7, 8, 16])
        alternate = transform(obs, [[2, 3], [0, 4, 1], [3, 1]])
        for v in (obs, alternate):
            x = features(v, [[0]]*16)
            self.assertEqual((x["capacity"], x["removable"]), (1, 4))
            self.assertEqual(circuit_widths(v["response"]), [4])

    def test_two_relations(self):
        # Both have rank 12, a two-dimensional kernel and the very same
        # removable buttons. Only the last row differs, by one bit.
        basis = [1 << j for j in range(12)]
        for start, widths, sizes in ((4, [9, 9, 10], [4, 5, 5]), (3, [8, 10, 10], [4, 4, 6])):
            r = basis + [sum(basis[:9]), sum(basis[start:])]
            x = features(dict(lines=12, response=r), [[0]]*16)
            self.assertEqual((x["capacity"], x["removable"]), (2, 14))
            self.assertEqual(circuit_widths(r), widths)
            self.assertEqual(sorted(map(len, drop_classes(r))), sizes)
            self.assertEqual(sorted(14-s for s in sizes), widths)

    def test_blind_twins_and_controls(self):
        decisions = read("forecasts.json", FORECAST)
        plans = read("proposals.json", PROPOSALS)["plans"]
        cases, _, initial = prepare()
        validate(decisions, public(cases, initial), plans)
        report = read("scores.json", SCORES)
        self.assertEqual(report["cases"], cases)
        self.assertEqual(report["controls"]["false_splits"], 0)
        self.assertEqual(report["controls"]["sealed_installs"], 0)
        self.assertEqual(report["groups"]["long"]["bounded"], 0)
        self.assertEqual(report["groups"]["long"]["arms"]["probe"]["outcome"]["possible"], 768)

    def test_shadow_accounting(self):
        report = read("scores.json", SCORES)
        for group in report["groups"].values():
            self.assertEqual(group["arms"]["always"]["cost"]["edits"],
                             group["arms"]["sham"]["cost"]["edits"])
            for arm in group["arms"].values():
                self.assertEqual(arm["cost"]["drafts"], 32*len(group["ids"]))
                self.assertEqual(arm["outcome"]["split"], sum(arm["split"]))


if __name__ == "__main__":
    unittest.main()
