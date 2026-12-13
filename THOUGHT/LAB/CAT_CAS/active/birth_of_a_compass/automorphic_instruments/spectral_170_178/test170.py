"""Red-team the information boundaries with synthetic cases and a stripped input.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test170.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer selective purchases between arithmetic and wave observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment in a supplied modular model
OFF-FRAME: resolves individual Maass states and predicts a withheld node
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import unittest

import numpy as np

from band170 import COUNT, PRIMES, load
from complete170 import COMPLETED, a, components, infer
from observe170 import STEPS, estimate, ten_prefixes
from choose170 import decide, pair, warn
from prime_observer import dirichlet_coefficients


class Checks(unittest.TestCase):
    def test_distances(self):
        one = [[1., 2., 3.]]
        self.assertEqual(pair(one, [[1., 2.03, 3.]])["pairs"], [[0, 0]])
        self.assertFalse(pair(one, [[1., 2.030000001, 3.]])["pairs"])
        self.assertFalse(pair(one, [[1., 1., 3.]])["pairs"])
        self.assertFalse(pair(one*2, one*2)["pairs"])
        self.assertFalse(pair(one, [[]])["pairs"])
        with self.assertRaises(ValueError):
            pair(one, [[1., 2., 3., 4.]])

    def test_warnings(self):
        self.assertFalse(warn(dict(valid=True, gap=4000000)))
        for status, gap in [(True, 4000001), (False, 0), (True, None)]:
            self.assertTrue(warn(dict(valid=status, gap=gap)))

    def test_no_fourth_and_no_cross_subsidy(self):
        wave = [[j+1, j+2, j+3] for j in range(COUNT)]
        def read(j, name):
            return dict(valid=j != 1 and (j != 0 or name != "10"),
                        gap=0, eight=wave[j])
        plan = decide("joint", wave, read)
        self.assertEqual(plan["budgets"], ["11", "16"]+["10"]*(COUNT-2))
        self.assertEqual(plan["blocked"], [1])
        self.assertEqual(len(plan["pairs"]), COUNT-1)
        self.assertEqual(sum(len(r["bits"]) for r in plan["rounds"]), COUNT+4)
        self.assertEqual(decide("match", wave, read)["budgets"], ["10"]*COUNT)
        for arm in ("adjacent", "separated", "public"):
            choice = decide(arm, wave, read)
            self.assertEqual(choice["budgets"].count("11"), 55)
            self.assertEqual(len(choice["placement"]["bits"]), 0 if arm == "public" else 54)

    def test_affine_direction(self):
        prefix = [.1*j for j in range(10)]
        base, slope = components(prefix, 0)[0]
        for x in (-1.23, -.75, .36, 1.):
            coeff = dirichlet_coefficients(PRIMES[:11], [*prefix, x])
            # Compare to a dense sum with all zero coefficients retained.
            spectrum = np.exp(-np.outer(a.LINE, np.log(np.arange(1, 513))))@coeff
            spectrum[[0, -1]] *= .5
            np.testing.assert_allclose(base+x*slope, spectrum, atol=1e-12, rtol=1e-12)
        with self.assertRaises(ValueError):
            components(prefix+[.25], 0)
        with self.assertRaises(ValueError):
            estimate(0, prefix, 170., [1., 2., 3., 4.])

    def test_reordered_ten_only(self):
        prefixes = ten_prefixes()
        sealed = load(COMPLETED)["rows"]
        jobs = [(j+10000, p) for j, p in reversed(list(enumerate(prefixes)))]
        self.assertTrue(all(len(p) == 10 for j, p in jobs))
        # No full input object, catalogue identifiers, waves or r passed in.
        # Disable all Python file opening for the entire estimator replay.
        with ThreadPoolExecutor(max_workers=4) as pool:
            with patch("builtins.open", side_effect=AssertionError("File opened")), \
                 patch("io.open", side_effect=AssertionError("File opened")):
                restored = list(pool.map(infer, jobs))
        for one, two in zip(sealed, reversed(restored), strict=True):
            self.assertNotEqual(one["receipt"]["before"], two["receipt"]["before"])
            self.assertEqual(one["receipt"]["readout"], two["receipt"]["readout"])
            self.assertEqual({k: v for k, v in one.items() if k != "receipt"},
                             {k: v for k, v in two.items() if k != "receipt"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
