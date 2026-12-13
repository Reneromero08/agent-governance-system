"""Check the extra composite cells, exact inversion, and calibration of the fifth contrast.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_four208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import product
import unittest

from four_box208 import composite_cells, estimate, fifth, inverse
from pairbox206 import dot


def recurrence(n, inputs):
    x = Q(1)
    for p, v in inputs.items():
        a, b = 1, v
        while n%p == 0:
            n //= p
            a, b = b, v*b-a
        x *= a
    if n != 1:
        raise ValueError("Unrecognized factor")
    return x


class Tests(unittest.TestCase):
    def test_cells(self):
        p = [0, -1225178, 187659, 1300225, 1847630, 82981, -1167866, 0, 0, 0, 0]
        a = [Q(-5, 7), 0, 0, 0, 0, Q(8, 11)]
        box = composite_cells(p, a)
        val = [Q(v, 10**6) for v in p[:7]]+[a[0], a[5]]
        delta = [Q(1, 2*10**6)]*7+[Q(1, 100), Q(1, 1000)]
        base = dict(zip((2, 3, 5, 7, 11, 13, 17, 37, 53), val, strict=True))
        for k, (x, r) in box.items():
            self.assertEqual(recurrence(k, base), x)
        for signs in product((-1, 1), repeat=len(base)):
            inp = {k: x+s*d for (k, x), s, d in zip(base.items(), signs, delta, strict=True)}
            for k, (x, r) in box.items():
                self.assertLessEqual(abs(recurrence(k, inp)-x), r)

    def test_held(self):
        target = list(map(Q, [3, 4, 8, 9]))
        state = [Q(1, 4), Q(1, 2), Q(0), Q(0)]

        def reading(x):
            m = [Q(x)**j for j in range(4)]
            # The 107 response is twice its physical gain because of the box.
            noise = [Q(2), Q(2*x**4), Q(0), Q(0)]
            y = dot(m, target)+dot(noise, state)
            return m, y, noise, y
        fit, bounds = estimate([reading(x) for x in range(4)])
        data = fifth(reading(4), fit, bounds)
        self.assertEqual(Q(data["next107"]["point"]), 1)
        self.assertEqual(Q(data["next107"]["radius"]), 0)
        self.assertTrue(data["inside"])
        self.assertEqual(2*abs(Q(data["residual"])), Q(data["shared"]))

    def test_singular(self):
        self.assertIsNone(inverse([[1, 2], [2, 4]]))


if __name__ == "__main__":
    unittest.main()
