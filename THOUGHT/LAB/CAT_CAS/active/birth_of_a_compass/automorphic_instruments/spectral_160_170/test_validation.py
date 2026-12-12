"""Check ambiguity, budget paths, held-out scoring and old-panel reproduction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_validation.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test matching and selective purchases without a fourth-coordinate cue
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic cases and a previous exploration panel
"""
from decimal import Decimal
import unittest

import numpy as np

from evaluate_band import distances, fast_pairs, gap, grades
from match160 import match, redacted_replay, wave_order
from panel160 import BoundedContour, Contour, load, prior
import transfer_policy as old_reader


def triple(x):
    return [x, 2., 3.]


class ValidationTests(unittest.TestCase):
    def test_earlier_collision_with_new_permutations(self):
        w = load(prior.WAVES)["forms"]
        p = load(old_reader.BLIND)["rows"]
        rows = wave_order(len(w))
        truth = [rows.index(i) for i in prior.order()]
        result = match([w[i]["first_three"] for i in rows], [x["prediction"][:3] for x in p])
        self.assertEqual(len(result["eligible"]), 123)
        self.assertEqual(len(result["strict"]), 120)
        self.assertEqual(result["reciprocal"], sorted([i, j] for j, i in enumerate(truth)))

    def test_exact_boundary_incomplete_readings_and_ties(self):
        t = triple(1.)
        self.assertEqual(match([t], [triple(1.03)])["reciprocal"], [[0, 0]])
        self.assertEqual(match([t], [triple(1.030000001)])["reciprocal"], [])
        for pair in ([t, t], [triple(.99), triple(1.01)], [[], [1., 2.]]):
            for wave, prime in (([t, []], pair), (pair, [t, []])):
                result = match(wave, prime)
                self.assertEqual(result["reciprocal"], [])
                self.assertFalse(fast_pairs(distances(result, 2)).any())
        with self.assertRaises(ValueError):
            match([t], [t+[4.]])

    def test_recompute_even_previously_assigned_columns(self):
        # The second column buys 11, displacing the first from its original match.
        # The first then buys 11 too. No other data exist in this fixture.
        waves = [triple(1.), triple(1.04)]
        bank = [{"10": triple(1.012), "11": triple(1.042)},
                {"10": triple(1.08), "11": triple(1.002)}]
        result = redacted_replay(waves, bank)
        self.assertEqual([s["unresolved"] for s in result["trace"]], [[1], [0], []])
        self.assertEqual(result["trace"][-1]["reciprocal"], [[0, 1], [1, 0]])
        self.assertEqual(result["budgets"], [11, 11])
        self.assertEqual(result["accesses"], 4)

    def test_plateau_stops_without_guessing(self):
        bank = [{k: triple(1.1) for k in ("10", "11", "13", "16")}]
        result = redacted_replay([triple(1.)], bank)
        self.assertEqual(result["budgets"], [16])
        self.assertEqual(result["trace"][-1]["unresolved"], [0])
        self.assertEqual(result["trace"][-1]["extend"], [])

    def test_independent_fourth_cannot_rescue_a_wrong_match(self):
        ok = gap([4.03], ["4"]) <= Decimal(".03")
        bad = gap([4.030000001], ["4"]) <= Decimal(".03")
        self.assertEqual((ok, bad), (True, False))
        stats, passed = grades([[1, 0], [0, 1], [2, 2], [3, 3]], [0, 1, 2, 3], [ok, ok, bad, ok])
        self.assertEqual(stats, dict(correct=2, wrong=2, unpaired=0, end_to_end=1))
        self.assertEqual(passed, {3})

    def test_chunked_quadrature(self):
        points = np.linspace(1., 400., 8195)
        x = np.vstack([points, points[::-1]])
        small, base = BoundedContour.build(1.5, 64), Contour.build(1.5, 64)
        np.testing.assert_allclose(small.scaled_k(x, 165.), base.scaled_k(x, 165.),
                                   atol=1e-14, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
