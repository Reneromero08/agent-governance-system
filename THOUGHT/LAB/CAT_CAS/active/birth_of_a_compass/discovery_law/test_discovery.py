"""Small exact controls, counterexamples, frame changes and the learned instrument.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_discovery
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from fractions import Fraction
from itertools import combinations, product
import unittest

import numpy as np

from guard import guarded
from independent import act, group, inverse
from instrument import census, stability
from observer import fit_model
from panels import Bench, inputs
from predict import forecast


def literal(routes, i, j, x):
    # Distinct from the bit-mask evaluator. Count each voter with its multiplicity.
    classes = {}
    frames = group(len(x))
    for m in frames:
        key = tuple(act(inverse(m), act(a, m)) for a in routes)
        y = act(m, x)
        classes.setdefault(key, []).append(y[i] == y[j])
    return Fraction(sum(len(v) for v in classes.values() if len(set(v)) == 1), len(frames))


class DiscoveryTests(unittest.TestCase):
    def test_small_arbitrary_inputs(self):
        for n in (2, 3):
            for a in group(n):
                for i, j in combinations(range(n), 2):
                    expected = forecast([a], i, j).probability
                    for x in product((-1, 1), repeat=n):
                        self.assertEqual(literal([a], i, j, x), expected)

    def test_conjugation_and_exchange(self):
        routes = [(-3, -4, -2, 1), (1, -3, -2, -4)]
        for h in group(4):
            recoded = [act(inverse(h), act(a, h)) for a in reversed(routes)]
            for i, j in combinations(range(4), 2):
                actual = forecast(recoded, abs(h[j])-1, abs(h[i])-1)
                self.assertEqual(actual.probability, forecast(routes, i, j).probability)

    def test_cycle_and_equal_components(self):
        # Swapping two indistinguishable components can change the question.
        self.assertEqual(forecast([(2, 1, 4, 3)], 0, 1).probability, Fraction(1, 2))
        self.assertEqual(forecast([(2, 1, 4, 3)], 0, 2).probability, 0)
        self.assertEqual(forecast([(2, 1, 4, 3), (-1, 2, 3, 4)], 0, 1).probability, 1)
        self.assertEqual(forecast([(-1,)], 0, 0).probability, 1)

    def test_opposite_holonomy(self):
        a, b = forecast([(-3, -4, -2, 1)], 0, 3), forecast([(-3, -4, 2, 1)], 0, 3)
        self.assertEqual((a.rank, b.rank), (2, 2))
        self.assertEqual((a.consistent, b.consistent), (False, True))
        self.assertEqual((a.probability, b.probability), (0, Fraction(1, 4)))

    def test_bad_input(self):
        for routes in ([], [(1, 1)], [(1, -2), (1, 2, 3)], [(0, -2)]):
            with self.assertRaises(ValueError):
                forecast(routes, 0, 1)
        with self.assertRaises(ValueError):
            forecast([(1, 2)], -1, 0)

    def test_upper_bound_at_three(self):
        x = inputs(3)
        for a in group(3):
            model = fit_model(x, [act(a, z) for z in x])
            for i, j in combinations(range(3), 2):
                table = census(model, (i, j))
                exact = literal([a], i, j, x[0])
                self.assertEqual(stability(table, 6), stability(table, 9))
                self.assertGreaterEqual(stability(table, 6), exact)
                if all(abs(port) != t for t, port in enumerate(a, 1)):
                    self.assertEqual(stability(table, 6), exact)

    def test_repeated_access_and_identity(self):
        bench = Bench()
        route = (1, 2, 3, 4)
        model = bench.calibrate(route)
        self.assertEqual(stability(census(model, (0, 1)), 6), 1)
        self.assertEqual(literal([route], 0, 1, (1,)*4), 0)
        np.testing.assert_allclose(model.apply((1, -1, 1, 1), 32), [1, -1, 1, 1])
        self.assertEqual(bench.receipt()["disturbed"], 128)

    def test_reporting_guard(self):
        cases = [((1, 2, 3, 4), (0, "split")),
                 ((2, 1, 4, 3), (None, "abstain")),
                 ((2, 3, 4, 1), (Fraction(1, 4), "covered")),
                 ((2, 3, 4, -1), (0, "zero_bound"))]
        for a, expected in cases:
            panel = inputs(4)
            model = fit_model(panel, [act(a, z) for z in panel])
            hist = census(model, (0, 1))
            for table in (6, 9):
                self.assertEqual(guarded(model, (0, 1), table, stability(hist, table)), expected)
            self.assertEqual(guarded(model, (0, 1), 3, 0), (None, "unknown_relation"))


if __name__ == "__main__":
    unittest.main()
