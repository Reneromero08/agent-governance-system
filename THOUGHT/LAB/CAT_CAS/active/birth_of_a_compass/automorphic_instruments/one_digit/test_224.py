"""Test shared projections, resolution thresholds and two-cutoff controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh resolution224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

import cmath
from fractions import Fraction as Q
from math import log, pi
import unittest

from band224 import scope, prior, path
from couple224 import strips, project, strict
from gas_boxes208 import enclose, units
from resolution224 import score, record
from tail224 import longer, allowance, diameter, geometry, PRIMES
from reach218 import P, PROBES, prepare, T
from third222 import some_third
from two_heights import describe


class Projection(unittest.TestCase):
    def test_common(self):
        e = Q(1,8)
        matrix = [tuple(map(Q,row)) for row in [(0,0,1,1),(0,0,1,-1),(0,1,0,0),(0,0,0,0),(0,0,1,1)]]
        single,shared = strips(matrix,e)
        self.assertEqual(project(single)[0]["interval"],["-2","2"])
        self.assertEqual(project(shared)[0]["interval"],["-1/8","1/8"])
        self.assertTrue(strict(single,(0,1)))
        self.assertFalse(strict(shared,(0,1)))
        for x in (-e,0,e/2):
            for y in (-1,-e,0,e/2,e,1):
                self.assertEqual(strict(shared,(x,y)),some_third(matrix,x,y,e) is not None)

    def test_constant_and_empty_face(self):
        e = Q(1,10)
        for c,d in [(e,0),(2+e,1),(-2-e,-1)]:
            rows = [(c,Q(0),Q(0),Q(d))]*5
            self.assertFalse(project(strips(rows,e)[1])[0]["fits"])

    def test_route_restores(self):
        with scope():
            self.assertEqual(prior.path("direct.json"),"t224_direct.json")
            self.assertEqual(prior.LOW,224)
            with self.assertRaisesRegex(ValueError,"Wrong band"):
                path("t222_direct.json")
        self.assertEqual(prior.LOW,220)


class Tail(unittest.TestCase):
    def test_target_never_read(self):
        p = 139
        values = [Q(1,3)]*len(P)
        values[P.index(p)] = None
        actual = longer(values,p)
        later = [q for q in P if q<=157 and q!=p]
        self.assertEqual(actual,prepare(enclose(later,[units(Q(1,3),Q(1,3))]*len(later)),p))
        values[P.index(151)] = 0
        self.assertNotEqual(actual,longer(values,p))
        with self.assertRaisesRegex(ValueError,"Long prefix"):
            longer(values[:P.index(157)],p)

    def test_upper_bound(self):
        self.assertEqual((len(PRIMES),PRIMES[-1]),(1229,9973))
        for p in PROBES:
            for q in {max(157,p),p}:
                b,k = allowance(q)
                self.assertTrue(0<b<k<1 and diameter(p)<k)
                self.assertEqual(Q(geometry(p,q)["widened"]),T+(1+T)*k)
        self.assertLess(allowance(157)[1],allowance(139)[1])

    def test_inconsistent_cutoffs(self):
        # Disjoint open intervals, then a longer model admitting accuracy.
        def poly(a,b):
            return [((2,2),(-a-b,-a-b),(2*a*b,2*a*b))]
        s,l = poly(-2,-1),poly(-1,1)
        def label(qs):
            return describe(qs,Q(0),Q(-3,100),Q(3,100))["kind"]
        self.assertEqual(label(s),"wrong_only")
        self.assertEqual(label(l),"both")
        # The enclosure routine must separate even touching open sets
        # or explicitly report unresolved rounding. Use a strict gap here.
        self.assertEqual(label(s+poly(0,1)),"empty")
        self.assertEqual(label(s+poly(-2,1)),"wrong_only")


class Resolution(unittest.TestCase):
    def test_precise_gap(self):
        self.assertTrue(score(31,Q(3,100))>T*T>score(37,Q(1,25)))
        self.assertTrue(score(173,2)>T*T>score(179,2))
        for p in (2,31,37,139,179):
            r = record(p,[])
            self.assertEqual(r["resolvable"],p<=31)
            self.assertEqual(r["saturated"],p>=179)

    def test_disk_extremum(self):
        # Direct complex evaluations check the scaling, ratio direction and
        # antipodal maximum. The proof covers angles beyond this finite grid.
        for p in (2,3,31,37,139,179):
            u = p**-2.5
            for a in (Q(3,100),Q(1,25),Q(1),Q(2)):
                h = float(a)
                target = float(score(p,a))**.5
                peak = 0
                for rho in (1,.95,.5,0):
                    for j in range(65):
                        z = rho*cmath.exp(-(2.5+1j*pi*j/(32*log(p)))*log(p))
                        def f(x):
                            return (1-x*u+u*u)/(1-x*z+z*z)
                        err = abs((f(h)-f(-h))/(f(h)+f(-h)))
                        peak = max(peak,err)
                        self.assertLessEqual(err,target+2e-15)
                self.assertAlmostEqual(peak,target,places=13)


if __name__=="__main__":
    unittest.main()
