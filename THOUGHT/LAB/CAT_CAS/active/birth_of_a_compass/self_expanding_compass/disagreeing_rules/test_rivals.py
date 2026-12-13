"""Check aggregate predictions, ambiguity, impossible observations and legal bins.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separate rival explanations with one chosen instrument edit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software decks and signed integer update rules
"""
import unittest

import numpy as np

from relay_rivals import HERE, decode
from hypotheses import choose, eliminate, fit, release
from audit_rivals import faithful


class RivalChecks(unittest.TestCase):
    def test_ties_contradictions_and_release(self):
        for values, seen, expected in (([0, 0], 0, None), ([1, 1], 0, None),
                                       ([1, 0], 0, 1), ([0, 1], 0, 0)):
            live = eliminate([0, 1], values, seen)
            self.assertEqual(release(live), expected)

    def test_disagreement_across_live_only(self):
        # The last two proposals have the same split on live hypotheses.
        table = np.array([[1, 1, 1, 1, 5, 6], [0, 1, 0, 1, 0, 1], [1, 1, 2, 2, 3, 4]])
        for name, result in (("active", 1), ("passive", 0), ("inherited", 2)):
            self.assertEqual(choose(name, table, [0, 1, 2, 3], [1, 2, 3]), result)

    def test_unseen_inward_ties(self):
        row = [0]*144
        for j in range(8):
            row[2*j], row[18*j+17] = 1, -1
        self.assertTrue(faithful(row))
        row[1] = 1
        self.assertTrue(faithful(row))
        row[-1] = 0
        self.assertFalse(faithful(row))

    def test_no_rule_fits_a_false_empty_report(self):
        with self.assertRaisesRegex(ValueError, "Language exhausted"):
            fit([[1]])

    def test_equations_match_every_archived_observation(self):
        first = decode((HERE/"../learning_edits/edit1.holo").read_bytes())["geometry"]["coordinates"]
        examples = first["journal"][0]["data"]["examples"]
        program = fit(examples)
        def evaluate(test, k):
            a, b, c, op = test
            move = (1+k//2%8)*(-1 if k%2 else 1)
            gap = k//16
            value = a*gap+b*move
            return int(value == c if op == "=" else value <= c)
        for (a, b), votes in zip(program["formulas"], program["votes"], strict=True):
            for row in examples:
                total = sum((evaluate(a, k)-evaluate(b, k))*n for k,n in row[:-1])
                self.assertEqual(total, row[-1])
            self.assertEqual(len(votes), 144)
        self.assertEqual(sum(map(faithful, program["votes"])), 1)


if __name__ == "__main__":
    unittest.main()
