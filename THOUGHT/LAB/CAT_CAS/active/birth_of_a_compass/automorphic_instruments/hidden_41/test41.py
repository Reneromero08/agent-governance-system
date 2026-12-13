"""Falsification examples, numerical checks and information boundaries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test41
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from itertools import combinations
import unittest

import mpmath as mp
import numpy as np

from base41 import P, NEW, check
from design import LAST, Q, THETA, choose, factor, kernel, measure, solve
from fit41 import fit
from nodes41 import decide
from prime_observer import dirichlet_coefficients


class Sanity(unittest.TestCase):
    def test_hecke_factorization(self):
        v = np.linspace(-1.7, 1.6, len(P))
        w, g = factor(v)
        q = np.linspace(.3, -1.8, len(Q))
        ref = dirichlet_coefficients((*P, *Q), np.r_[v, q], limit=LAST)
        np.testing.assert_allclose(w@np.r_[1., q], ref, atol=3e-14)
        for i in range(len(P)):
            change = np.eye(len(P))[i]*1e-6
            def known(delta):
                return dirichlet_coefficients(P, v+delta, limit=LAST)
            d = (known(change)-known(-change))/(2e-6)
            np.testing.assert_allclose(g[:, i], d, rtol=1e-7, atol=1e-8)

    def test_direct_bessel(self):
        # Compare the shifted contour to an unrelated high-precision implementation.
        u = np.array([.35])
        r = 181.25
        k, dk = kernel(u, r)
        with mp.workdps(75):
            for pos, n in [(0, 1), (0, 19), (1, 37), (1, 41), (1, 43), (1, 47)]:
                y = mp.exp(mp.mpf(".35")*(-1)**pos)
                def value(t):
                    v = mp.exp(t*THETA)*mp.besselk(1j*t, 2*mp.pi*n*y)
                    return n*y**mp.mpf("1.5")*mp.re(v)
                t, h = mp.mpf(r), mp.mpf("1e-12")
                reference = float(value(t))
                derivative = float((value(t+h)-value(t-h))/(2*h))
                self.assertLess(abs(k[pos, n-1]-reference), 1e-10)
                self.assertLess(abs(dk[pos, n-1]-derivative), 1e-10)

    def test_choice_ignores_readings(self):
        prefix = check("prefixes.json")["panels"][NEW][0]
        data = measure(prefix, 181.)
        left = solve(data)
        data[:, 4] = np.linspace(-33., 17., 17)
        right = solve(data)
        for key in left:
            self.assertEqual(left[key]["sites"], right[key]["sites"])
        self.assertNotEqual(left["primary"]["raw"], right["primary"]["raw"])

    def test_bad_packet_and_no_fourth(self):
        for x in ([0.]*11, [0.]*13, [np.nan]*12):
            with self.assertRaises(ValueError):
                fit(x)
        with self.assertRaises(ValueError):
            decide([[1., 2., 3., 4.]], [[1., 2., 3.]])
        triple = [[1., 2., 3.]]
        self.assertEqual(decide(2*triple, 2*triple)["pairs"], [])
        self.assertEqual(decide(triple, [[1., 2., 3.03]])["pairs"], [[0, 0]])

    def test_degeneracy(self):
        choices, pairs = choose([3.]*17, [1.]*17, [1.]*17)
        self.assertEqual(choices["primary"], ())
        self.assertFalse(pairs)

    def test_third_reading(self):
        # Radius 1 on slopes (0,1,2). A third reading forces the slope to zero.
        m = [0, 2, 0]
        intervals = [((m[j]-m[i]-2)/(j-i), (m[j]-m[i]+2)/(j-i))
                     for i, j in combinations(range(3), 2)]
        self.assertEqual(intervals[1], (-1, 1))
        self.assertEqual((max(a for a, b in intervals), min(b for a, b in intervals)), (0, 0))

    def test_mixed_signs(self):
        s, w = [-1, 1, 3], [2, 1, 2]
        _, pairs = choose(s+[3]*14, [1]*17, w+[100]*14)
        self.assertEqual(min(pairs, key=lambda p: pairs[p][0]), (0, 2))
        self.assertEqual(min(pairs, key=lambda p: pairs[p][1]), (0, 1))
        self.assertEqual(pairs[0, 2][:2], (1., 2.))
        self.assertEqual(pairs[0, 1][:2], (1.5, 1.5))


if __name__ == "__main__":
    unittest.main()
