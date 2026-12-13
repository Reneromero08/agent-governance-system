"""Exercise the paired inverse, composite enclosure and transport of the earlier instruments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_208.py -v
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
from unittest.mock import patch

import numpy as np

from missing208 import combine, composites, dot, error_pair, norm, recover
from predict208 import COLUMNS, DESIGNS, SITES, columns, design, loan, model, offsets, shape, solve


class Tests(unittest.TestCase):
    def test_joint(self):
        rng = Random(538208)
        for case in range(200):
            a, b = [[Q(rng.randrange(-5, 6), 3) for _ in range(1+case%5)] for _ in range(2)]
            s, t = (Q(rng.randrange(-5, 6), 4) for _ in range(2))
            if s == t:
                with self.assertRaises(ValueError):
                    error_pair(a, b, s, t)
                continue
            du, dv, radii, independent = error_pair(a, b, s, t)
            q = []
            for z in product((-1, 1), repeat=len(a)):
                x, y = dot(a, z), dot(b, z)
                u, v = dot(du, z), dot(dv, z)
                self.assertEqual((x, y), (u+s*v, u+t*v))
                q.append((abs(u), abs(v)))
            self.assertEqual(tuple(map(max, zip(*q))), radii)
            self.assertTrue(all(x <= y for x, y in zip(radii, independent)))

    def test_coincident(self):
        def fit(n):
            return dict(pairs=n, values={"89": .4}, row=[0.]*(n+11), tail=[1.]*7,
                        errors={"89": dict(radius=dict(primary="0"))})
        result = recover([0]*11, fit(45), fit(46))
        self.assertFalse(result["valid"])
        self.assertNotIn("u", result)
        self.assertNotIn("v", result)

    def test_composite(self):
        rng = Random(538209)
        for _ in range(25):
            p = [rng.randrange(-2*10**6, 2*10**6) for j in range(11)]
            p[1] = 0
            guard = composites(p)
            for sign in product((-1, 1), repeat=6):
                x, y, z, v, w, t = [Q(2*p[i]+eps, 2000000)
                                     for i, eps in zip((0, 1, 2, 3, 4, 6), sign)]
                for n, q in ((98, x*(v*v-1)), (99, (y*y-1)*w), (100, (x*x-1)*(z*z-1)), (102, x*y*t)):
                    value, radius = guard[n]
                    self.assertLessEqual(abs(value-q), radius)

    def test_shared_inconsistency(self):
        a, b = [Q(1), Q(1)], [Q(1), Q(0)]
        d = Q(3, 2)
        self.assertTrue(norm(combine(a, b)) < d <= norm(a)+norm(b))

    def test_seven_columns(self):
        r = 206.25
        for c in (10, 11):
            extra = offsets(c)
            u = np.r_[np.log(2*np.pi*41/r)+np.array(design.STEPS)/100, np.arange(12)/100]
            with patch.object(design, "LAST", 103):
                direct = design.both(shape.append(u, r, SITES+extra)[0])[:, 96:]
            np.testing.assert_array_equal(direct, columns(r, extra))

    def test_old_fits(self):
        # Check transport against a saved packet. No fresh reference is read.
        from forecast206 import reader, check
        p = reader()[0]
        t = check("predictions.json")["details"][0]["estimates"]["six"]["raw"]
        x = loan([i/1e6 for i in p])[0], t[4], t[0]
        est = check("extension.json")["rows"][0]
        for c, n in DESIGNS[:2]:
            s = offsets(c)
            with patch.multiple(model, TARGETS=COLUMNS[:n], kernel=lambda u, r: shape.append(u, r, SITES+s)):
                self.assertEqual(solve(x, s, n), est[str(c)+"-"+str(n)])


if __name__ == "__main__":
    unittest.main()
