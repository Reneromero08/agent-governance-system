"""Regression tests for the opposite-phase bound, the shared filter and the harmonic check.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest test_filter224
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a representation before seeing any comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite readout tests
OFF-FRAME: tests of interval, Fourier and control calculations
"""
from fractions import Fraction as Q
from math import cos
import unittest

import gas_preflight as g
from filter224 import sample_weights,readers
from harmonic224 import harmonic
from shared_log import verify, envelope, P
from sigma224 import first


class TestGate(unittest.TestCase):
    def test_symmetric(self):
        for p in (2,31,37,139):
            for k in (12,17,25,45):
                l,h = g.bracket(p,k,k)
                for v,b in zip(g.w(p,k),(l,h)):
                    self.assertEqual(2*g.ACC*v/(1+(g.ACC*v)**2),b)

    def test_unmatched_centers(self):
        for site in (12,21,25,38):
            a,b = g.w(5,25)[0],g.w(5,site)[0]
            f = lambda x:(1-a*x)/(1+b*x)
            lst = [(f(Q(j,100)-g.ACC),f(Q(j,100)+g.ACC)) for j in range(-197,198)]
            minimum = min((x-y)/(x+y) for x,y in lst)
            self.assertGreaterEqual(minimum,g.contrast(a,b))
            self.assertLess(minimum-g.contrast(a,b),Q(1,1000000))

    def test_no_answers(self):
        def fail(*args):
            self.fail("Used a reading")
        def report(p,why):
            return why
        self.assertEqual(g.dispatch(139,157,fail,report),"precision")
        self.assertEqual(g.dispatch(31,157,fail,report),"tail")
        self.assertEqual(g.dispatch(31,157,fail,report,tail="known"),"prefix")
        self.assertEqual(g.decide(139,157,15,15)[1],"no_bound")
        for p,c in ((1,11),(4,11),(37,31)):
            with self.assertRaises(ValueError):
                g.decide(p,c)
        with self.assertRaises(ValueError):
            g.decide(37,37,tail="silent")

    def test_sufficient_boundary(self):
        for s,b,n in ((17,17,85985153),(16,25,4105698802)):
            self.assertEqual(first(s,b,"unit"),n)
            self.assertEqual(g.decide(139,n,s,b,tail="unit",prefix_exact=True)[0],"gas")
            self.assertEqual(g.decide(139,n-1,s,b,tail="unit",prefix_exact=True)[1],"tail")
        self.assertEqual(g.decide(139,10**8,17,17,tail="hecke",prefix_exact=True)[1],"tail")


class TestLog(unittest.TestCase):
    def test_design(self):
        best,table = verify()
        self.assertEqual((best["m"],best["order"],best["prime"],best["queries"]),(80,6,127,31678))
        self.assertEqual(len(table),8)
        self.assertTrue(all(envelope(p,6,80)<Q(3,100) for p in P))
        self.assertGreater(envelope(127,6,79),Q(3,100))

    def test_absent_and_single(self):
        import numpy as np
        w,t = sample_weights(6,80)
        mat,_ = readers(w,t)
        self.assertLess(np.max(np.abs(mat@np.ones(len(t)))),1e-6)
        for p in (2,139,163):
            est = mat@(np.cos(t*np.log(p))/p**1.4)
            self.assertAlmostEqual(est[P.index(p)],1,places=8)

    def test_recurrence(self):
        for k in (1,2,3,7):
            for a in (.2,.8,1.4,2.9):
                self.assertAlmostEqual(harmonic(2*cos(a),k),2*cos(k*a),places=12)


if __name__=="__main__":
    unittest.main()
