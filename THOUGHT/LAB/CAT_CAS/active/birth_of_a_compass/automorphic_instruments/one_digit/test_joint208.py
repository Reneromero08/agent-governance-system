"""Audit exact common-error calculations against independent small constructions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_joint208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import product
import unittest

from joint208 import polygon, scale


class Cases(unittest.TestCase):
    def test_rectangle(self):
        p = polygon(list(map(Q, (1, 0, -2, 0))), list(map(Q, (0, 2, 0, 0))))
        self.assertEqual(p[2], 1)
        for x, y in product(range(-4, 5), repeat=2):
            self.assertEqual(scale(p, Q(x), Q(y))[0], max(abs(Q(x, 3)), abs(Q(y, 2))))

    def test_diagonal(self):
        p = polygon([Q(1), Q(1)], [Q(1), Q(-1)])
        self.assertEqual(p[2], Q(1, 2))
        self.assertEqual(scale(p, Q(2), Q(2))[0], 2)
        self.assertEqual(scale(p, Q(1), Q(1))[0], 1)
        self.assertEqual(scale(p, Q(0), Q(0))[0], 0)

    def test_hexagon(self):
        p = polygon(list(map(Q, (1, 0, 1))), list(map(Q, (0, 1, 1))))
        self.assertEqual(p[2], Q(3, 4))
        # Solve for the third variable. The smallest radius is half the
        # range of the three centers 0, x and y.
        for x, y in product(range(-4, 5), repeat=2):
            self.assertEqual(scale(p, Q(x), Q(y))[0], Q(max(0, x, y)-min(0, x, y), 2))

    def test_singular(self):
        with self.assertRaises(ValueError):
            polygon([Q(1), Q(2)], [Q(3), Q(6)])


if __name__ == "__main__":
    unittest.main()
