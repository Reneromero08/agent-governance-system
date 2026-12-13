"""Synthetic input, affine expansion and exact decision checks for the 37 reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test37.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states
"""
import unittest

import numpy as np

from base37 import BANDS, P, check
from direct37 import factor
from endpoints import adjust
from fit37 import a, spectrum
from nodes37 import decide
from prime_observer import dirichlet_coefficients


class Checks(unittest.TestCase):
    def test_affine(self):
        prefix = [.12*i-.4 for i in range(11)]
        dense = np.exp(-np.outer(a.LINE, np.log(np.arange(1, 513))))
        dense[[0, -1]] *= .5
        base, slope = spectrum(prefix)[0]
        for x in (-1.97, -.01, 0., .64, 1.91):
            original = dirichlet_coefficients([*P, 37], [*prefix, x])
            np.testing.assert_allclose(dense@original, base+x*slope, rtol=1e-12, atol=1e-12)
            full = dirichlet_coefficients([*P, 37, 41, 43], [*prefix, x, -.71, .56])
            independently = factor(prefix, 512)@np.array([1., x, -.71, .56])
            np.testing.assert_allclose(full*np.arange(1, 513), independently, atol=1e-10)

    def test_no_tail(self):
        for n in (10, 12, 16):
            with self.assertRaises(ValueError):
                spectrum([.3]*n)
        one = [.3]*11
        left, a1 = spectrum(one, seed=972)
        right, a2 = spectrum(one, seed=9)
        self.assertNotEqual(a1["before"], a2["before"])
        np.testing.assert_array_equal(left, right)

    def test_distances(self):
        one = [[1., 2., 3.]]
        self.assertEqual(decide(one, [[1., 2., 3.03]])["pairs"], [[0, 0]])
        for other in ([], [1., 1., 3.], [1., 2., 3.030000001]):
            self.assertEqual(decide(one, [other])["pairs"], [])
        self.assertEqual(decide(one*2, one*2)["pairs"], [])
        with self.assertRaises(ValueError):
            decide(one, [[1., 2., 3., 4.]])

    def test_endpoint_and_bessel_checks(self):
        self.assertIsNone(adjust([], dict(training=1e-6, held=1e-6)))
        rows = check("fits.json")["panels"]
        fresh = check("endpoints.json")["panels"]
        direct = check("direct.json")["panels"]
        for k in BANDS:
            for j, row in enumerate(rows[k]):
                if max(row["training"], row["held"]) > 1e-6:
                    refined = fresh[k][str(j)]
                    self.assertLessEqual(refined["training"], row["training"])
                    for part in ("original", "refined"):
                        self.assertLess(refined[part]["gap"], 1e-7)
                else:
                    self.assertNotIn(str(j), fresh[k])
                    self.assertLess(abs(row["locations"]["p37"]["value"]-
                                        direct[k][j]["p37"]["value"]), 1e-7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
