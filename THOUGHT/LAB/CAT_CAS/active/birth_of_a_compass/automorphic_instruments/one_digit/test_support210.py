"""Challenge the derivative certificate with identities, corner values and exact agreement.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh test_support210.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import unittest
from fractions import Fraction as Q
from itertools import product

from gas_boxes208 import SCALE as S, SITES, ZERO, ONE, compare, delta, factor
from gas_gap208 import PRIMES
from support210 import dot, jet, projected, product as multiply, CUTOFF


class Support(unittest.TestCase):
    def test_unrounded_dot(self):
        self.assertEqual(dot((-5, 9), ((-6, 10), (1, 4))), (-41, 66))
        self.assertEqual(dot((0, 3), ONE), ZERO)

    def test_partial(self):
        # Each affine factor has a constant coefficient derivative.
        cells = [(x*S, x*S) for x in (-1, 0, 1)]
        for site in SITES:
            base, partials = jet(cells, site)
            for i in range(len(cells)):
                w = cells[:]
                w[i] = (w[i][0]+S, w[i][1]+S)
                step = delta(jet(w, site)[0], base)
                for x, y in zip(step, partials[i], strict=True):
                    self.assertLessEqual(max(x[0], y[0]), min(x[1], y[1]))
                    # The phase enclosure uses repeated squaring. Check 24
                    # decimal places and agreement with a separate evaluation.
                    self.assertLess(x[1]-x[0]+y[1]-y[0], S//10**24)
                import mpmath as mp
                with mp.workdps(80):
                    z = [mp.power(p, -mp.mpc(site[0]/2, site[1])) for p in PRIMES[:3]]
                    value = -z[i]*mp.fprod(1-(j-1)*v+v*v for j, v in enumerate(z) if i != j)
                    for j, exact in enumerate((value.real*S, value.imag*S)):
                        for box in (step[j], partials[i][j]):
                            self.assertLessEqual(box[0], exact)
                            self.assertLessEqual(exact, box[1])

    def test_corners(self):
        cells = [(-1000, 5000), (S-5000, S+5000), (-S-2000, -S+2000)]
        w = [0, S, -S]
        r = [S+S//6, S//11]
        rect = [(z-10000, z+10000) for z in r]
        for j in range(7):
            bound, info = projected(cells, j, rect, w, r)
            self.assertGreater(bound, 1)
            self.assertEqual(info["anchor"]+sum(info["losses"]), info["floor"])
            for v in product(*cells, *rect):
                def p(s):
                    return multiply(factor(q, (x, x), s) for q, x in zip(PRIMES[:3], v[:3], strict=True))
                test = compare(p(SITES[0]), p(SITES[j+1]), tuple((x, x) for x in v[-2:]))
                self.assertLessEqual(bound, Q(test["distance2"][1], test["denominator2"][0])/CUTOFF)

    def test_perfect_fit(self):
        # The input range contains the ratio exactly at the center weight.
        cells = [(-S//10, S//10)]
        for j in range(7):
            z, _ = jet([(0, 0)], SITES[j+1])
            a, _ = jet([(0, 0)], SITES[0])
            # Perturb the anchor so that the direction is nonzero.
            from witness210 import nearest
            box = ((-2*S, 2*S), (-2*S, 2*S))
            t = nearest(a, z, box)
            rect = [(r[0]-10**15, r[0]+10**15) for r in t]
            score, _ = projected(cells, j, rect, [0], [t[0][0]+10**11, t[1][0]])
            self.assertEqual(score, 0)

    def test_outer_point_rejected(self):
        with self.assertRaises(ValueError):
            projected([(0, S)], 4, [(0, S)]*2, [S], [1, 1])


if __name__ == "__main__":
    unittest.main()
