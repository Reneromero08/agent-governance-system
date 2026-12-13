"""Cross-check the rational box solver against explicit vertex enumeration.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_206.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import product
from random import Random
import unittest

from pairbox206 import CUT, bounds, classify, dot


def vertices(a, b, d):
    # A hyperplane section of the box has vertices with at most one coordinate
    # strictly between -1 and 1. Include every corner when the rows coincide.
    g = [x-y for x, y in zip(a, b, strict=True)]
    values = []
    for corner in product((-1, 1), repeat=len(g)):
        gap = d-dot(corner, g)
        if not gap:
            values.append(dot(a, corner))
        for i, c in enumerate(g):
            if c and abs(corner[i]+gap/c) <= 1:
                values.append(dot(a, corner)+a[i]*gap/c)
    return values


class Trust(unittest.TestCase):
    def test_same_gains(self):
        v = bounds(Q(1), Q(1), [Q(3)], [Q(3)])
        self.assertEqual(Q(v["upper"]["error"]), 3)
        self.assertEqual(v["decision"], "open")
        v = bounds(Q(1), Q(0), [Q(3)], [Q(3)])
        self.assertEqual(v["decision"], "inconsistent")
        self.assertEqual(v["independent"], "open")

    def test_louder_second_row(self):
        v = bounds(Q(5), Q(8), [Q(4)], [Q(8)])
        self.assertEqual(v["midpoint"], "2")
        self.assertEqual(v["decision"], "miss")
        self.assertEqual(v["independent"], "open")

    def test_boundary(self):
        self.assertEqual(classify(-CUT, CUT), "pass")
        self.assertEqual(classify(CUT, 2*CUT), "open")
        self.assertEqual(classify(2*CUT, 3*CUT), "miss")
        self.assertEqual(classify(-3*CUT, -2*CUT), "miss")
        self.assertEqual(classify(1, 0), "inconsistent")

    def test_zero_and_ties(self):
        for a, b in (([Q(0)], [Q(0)]), ([Q(1), Q(4)], [Q(3), Q(12)])):
            self.assertEqual(bounds(Q(7), Q(7), a, b)["decision"], "pass")

    def test_independent_vertex_oracle(self):
        rng = Random(538206)
        for n in range(1, 6):
            for _ in range(40):
                a, b = [[Q(rng.randint(-4, 4), 3) for _ in range(n)] for _ in range(2)]
                d = Q(rng.randint(-13, 13), 4)
                v = bounds(d, Q(0), a, b)
                exact = vertices(a, b, d)
                if not exact:
                    self.assertEqual(v["decision"], "inconsistent")
                    continue
                for tag, target in (("lower", min(exact)), ("upper", max(exact))):
                    q = v[tag]
                    self.assertEqual(Q(q["error"]), target)
                    z = list(map(Q, q["world"]))
                    self.assertEqual(dot(a, z), target)
                    self.assertEqual(dot(b, z), target-d)
                    self.assertTrue(all(abs(t) <= 1 for t in z))
                self.assertEqual(Q(v["midpoint"]), d-(min(exact)+max(exact))/2)


if __name__ == "__main__":
    unittest.main()
