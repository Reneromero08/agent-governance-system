"""Exercise shifted grids, the two-copy criterion, a noisy sensor and wave normalization.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest test_196 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as F
import unittest
from unittest.mock import patch

import numpy as np

from band196 import COUNT, CEILING, WIDTH, P
from forecast196 import search_band,base
from gas196 import radial,product
from mixed196 import sensor,read,exact,stack,GOAL
from questions196 import details
from window import Dirichlet, ReflectionModel, grid


class Transfer(unittest.TestCase):
    def test_translation(self):
        x = np.linspace(-.7,.2,12)
        with search_band():
            self.assertEqual(base.span(198.,"moving"),8*228)
            self.assertEqual(base.COUNT,761)
            trial = base.Sweep(x,"moving")
            for r in (8.,195.3,197.98,198.):
                trial.calls = COUNT
                h = base.span(r,"moving")
                line,kernel = grid(h/8,8)
                v = Dirichlet(P,x).evaluate(line)
                v[[0,-1]] *= .5
                self.assertAlmostEqual(trial.defect(r),ReflectionModel(kernel,line,v).defect(r),places=12)
            self.assertEqual(CEILING+30,WIDTH)
        self.assertEqual(base.CEILING,196)

    def test_ratio(self):
        coeff = np.arange(1025,dtype=int)
        np.testing.assert_allclose(radial(coeff,196.2),radial(-2*coeff,196.2),atol=1e-13)
        self.assertEqual(len(product(np.zeros(12))),7)

    def test_boundaries(self):
        def row(a,b):
            return dict(lower=dict(value=a),upper=dict(value=b))
        d = details([row("-.01","0"),row("0",".001"),row(".1",".12")])
        self.assertEqual(d,dict(qualifies=True,bins=[5,6],signs=[None,True]))
        self.assertFalse(details([row("-8","-8"),row("0","0"),row("0","0")])["qualifies"])

    def test_mixed(self):
        # t = .002 u + .002 v + .001 w, independent inputs in [-1,1].
        # Both u,v are visible. The exact optimum equals .006.
        X = [[F(i==j) for j in range(4)] for i in range(4)]
        B = [[F(0)]*6 for _ in X]
        for j in range(4):
            B[j][j+2] = F(1,1000)
        B[2][:2] = [F(-2,1000)]*2
        y = [F(0)]*4
        L,U = F(-5,1000),F(5,1000)
        res = sensor(X,B,y,L,U,y,labels=(2,3))
        self.assertEqual(F(res["value"]),GOAL)
        self.assertEqual(res["reduced"]["primes"],[2,3])
        for a in range(-2,3):
            for b in range(-2,3):
                _,est = read(res["reduced"],{2:F(a,2),3:F(b,2)})
                for noise in (-1,1):
                    self.assertLessEqual(abs(est-F(a+b+noise,1000)),GOAL/2)
        with patch("mixed196.locate",side_effect=AssertionError):
            saved = (res["free"],res["signs"])
            replay = sensor(X,B,y,L,U,y,labels=(2,3),basis=saved)
            self.assertEqual(replay["value"],res["value"])
        with self.assertRaises(ValueError):
            exact(*stack(X,B,y,L,U,2),[],[])


if __name__ == "__main__":
    unittest.main()
