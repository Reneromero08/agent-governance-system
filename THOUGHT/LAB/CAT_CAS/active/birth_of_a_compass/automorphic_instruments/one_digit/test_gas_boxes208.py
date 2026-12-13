"""Challenge phase bounds and interval decisions with independent high precision and exact controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_gas_boxes208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import product
import unittest

import mpmath as mp

from gas_boxes208 import (ONE, SCALE, SITES, ZERO, compare, enclose,
                          log_bounds, mul, power_box, square_bounds, units)


class Tests(unittest.TestCase):
    def test_powers(self):
        with mp.workdps(90):
            for p in range(2, 108):
                if any(p%d == 0 for d in range(2, p)):
                    continue
                lo, hi = log_bounds(p)
                self.assertLessEqual(mp.mpf(lo.numerator)/lo.denominator, mp.log(p))
                self.assertGreaterEqual(mp.mpf(hi.numerator)/hi.denominator, mp.log(p))
                for site in SITES:
                    z = mp.power(p, -mp.mpc(mp.mpf(site[0])/2, site[1]))
                    for (a, b), v in zip(power_box(p, site), (z.real, z.imag), strict=True):
                        self.assertLessEqual(a, v*SCALE)
                        self.assertGreaterEqual(b, v*SCALE)
                        self.assertLess(b-a, 10**12)

    def test_signs(self):
        for a, b in product(range(-4, 5), repeat=2):
            r = units(Q(a, 7), Q(a+2, 7))
            s = units(Q(b, 13), Q(b+3, 13))
            low, high = mul(r, s)
            near, far = square_bounds((r, s))
            for x, y in product(r, s):
                self.assertLessEqual(low*SCALE, x*y)
                self.assertLessEqual(x*y, high*SCALE)
                self.assertLessEqual(near, x*x+y*y)
                self.assertLessEqual(x*x+y*y, far)

    def test_products(self):
        cells = [(Q(-5, 4), Q(-3, 4)), (Q(3, 7), Q(5, 7)), (Q(-1, 11), Q(3, 11))]
        bounds = enclose([2, 3, 7], [units(*t) for t in cells])
        with mp.workdps(90):
            for w in product(*cells):
                for (s, t), pair in zip(SITES, bounds, strict=True):
                    z = mp.mpc(mp.mpf(s)/2, t)
                    true = mp.fprod(1-mp.mpf(x.numerator)/x.denominator*p**(-z)+p**(-2*z)
                                    for p, x in zip((2, 3, 7), w, strict=True))
                    for (a, b), v in zip(pair, (true.real, true.imag), strict=True):
                        self.assertLessEqual(a, v*SCALE)
                        self.assertGreaterEqual(b, v*SCALE)

    def test_threshold(self):
        a = SCALE+SCALE//100000
        for (lo, hi), result in (((a, a), "excluded"), ((a-1, a-1), "inside"), ((a-1, a), "open")):
            self.assertEqual(compare(((lo, hi), ZERO), ONE, ONE)["state"], result)
        with self.assertRaises(ValueError):
            compare(ONE, (ZERO, ZERO), ONE)


if __name__ == "__main__":
    unittest.main()
