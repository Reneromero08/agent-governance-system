"""Guard the distinction between finding a missed pair and counting all roots.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test47
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether modelling a third omitted mode improves the first two estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
import unittest
import numpy as np

from base47 import check
from fit47 import fit
from probe import GRID, probe
from nodes41 import decide


class Checks(unittest.TestCase):
    def test_opposite_sign_inside(self):
        def two(t):
            v = np.asarray(t)
            return (v-1.938)*(v-1.966)
        result = probe(two, 2)
        self.assertEqual(result["original"], [])
        self.assertEqual(result["roots"], [1.938, 1.966])
        self.assertEqual(result["extra"], 1)

    def test_close_miss(self):
        result = probe(lambda t: (np.asarray(t)-1.951)**2+.00001, 2)
        self.assertEqual(result["extra"], 1)
        self.assertFalse(result["roots"])

    def test_analytic_counterexample(self):
        def hidden(t):
            x = np.asarray(t)
            return 1+x/20-2*np.sin(np.pi*32*x)**2
        self.assertTrue(np.all(hidden(GRID) > 0))
        self.assertTrue(np.all(hidden((GRID[:-1]+GRID[1:])/2) < 0))
        self.assertEqual(probe(hidden, 4)["roots"], [])

    def test_input_boundaries(self):
        with self.assertRaises(ValueError):
            fit([1.]*13)
        with self.assertRaises(ValueError):
            decide([[.2, .4, .6]], [[.2, .4, .6, .8]])

    def test_distinguish_old_results(self):
        scored = check("results.json")
        new = check("probe_results.json")["summary"]
        self.assertTrue(scored["all_weights"])
        self.assertFalse(scored["passed"])
        self.assertEqual(scored["nodes"]["three"]["both_001"], 28)
        self.assertEqual(new["three"]["both_001"], 29)
        self.assertEqual(new["three"]["changed"], [1])
        self.assertEqual(new["zero"]["changed"], [])


if __name__ == "__main__":
    unittest.main()
