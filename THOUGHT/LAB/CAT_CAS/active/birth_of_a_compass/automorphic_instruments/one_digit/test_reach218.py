"""Test strict inequalities, outward enclosures, competing constraints and subset propagation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_reach218
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import unittest

from evaluate218 import certificate, exclusion
from gas_boxes208 import ONE, SITES, units
from interval218 import classify
from pivot218 import ALL, ORDER, lattice
from reach218 import BOX, inputs, predict, prepare, roots, sign, T


def curve(center,radius,scale=10**32):
    # Exact scaled coefficients of (x-center)^2 - radius^2.
    return tuple((y*scale,y*scale) for y in (1,-center,center**2-radius**2))


class Quadratics(unittest.TestCase):
    def test_bounds(self):
        for center in range(-4,5):
            for radius in range(1,4):
                q = curve(center,radius)
                name,(l,r),(a,b) = roots(*q)
                self.assertEqual(name,"roots")
                self.assertTrue(l<=center-radius<=a<b<=center+radius<=r)
                for x in (Q(center-radius),Q(center+radius)):
                    self.assertEqual(sign(q,x),(0,0))
                for x in (Q(center),Q(center-3,2),Q(-1,7)):
                    z = (x-center)**2-radius**2
                    self.assertEqual(sign(q,x)[0],z*10**32*x.denominator**2)

    def test_strict(self):
        q = curve(0,1)
        self.assertEqual(predict([q],[q],Q(1),(Q(1),Q(1)))["status"],"fail")
        self.assertEqual(predict([q],[q],Q(0),(Q(0),Q(0)))["status"],"pass")
        self.assertEqual(predict([q],[q],Q(4),(Q(4),Q(2)))["status"],"fail")
        z = curve(1,0)
        self.assertEqual(roots(*z)[0],"empty")
        self.assertEqual(roots((-1,1),*q[1:])[0],"open")
        self.assertEqual(classify([{"range":[-1,0]}])[0],"open")
        self.assertEqual(classify([{"range":[0,1]}])[0],"fail")

    def test_conflict(self):
        # Each physical reading separately has a solution on both meshes.
        q = [curve(-2,1),curve(2,1)]+[curve(0,3)]*5
        tests = q+q
        r = predict(tests,tests,Q(0))
        self.assertEqual(r["status"],"fail")
        cert = certificate(r,tests,tests,BOX,set())
        self.assertTrue(cert["essential"])
        self.assertEqual(cert["kind"],"pair")
        for c,kind in ((5,"left"),(-5,"right")):
            tests = [curve(c,1)]*7
            r = predict(tests,tests,Q(0))
            self.assertEqual(exclusion(tests,BOX,r["outer"],set())["kind"],kind)

    def test_sufficient_only(self):
        a = [curve(0,1)]*7
        b = [curve(0,2)]*7
        r = predict(a,b,Q(-3))
        self.assertEqual(Q(r["value"]),Q(-999999,10**6))
        self.assertEqual(predict(a,b,Q(1),(Q(3,2),Q(3,2)))["status"],"open")

    def test_physical_form(self):
        # At x=0 the trailing factor differs from 1 by less than the threshold.
        aff = prepare([ONE]*len(SITES),163)
        qs = inputs(aff,[[[1,0]]*7],[T]*7)
        self.assertTrue(all(sign(q,Q(0))[1]<0 for q in qs))
        self.assertTrue(all(q[0][0]>0 for q in qs))


class Cells(unittest.TestCase):
    def test_arbitrary_pivot(self):
        for i in (0,4,10):
            rows = [dict(mask=m,status="excluded" if m==1<<i else "open",points=[]) for m in ORDER]
            rows[0]["points"] = [dict(mask=ALL^(1<<i),verdict="pass"),dict(mask=ALL,verdict="fail")]
            result = lattice(rows)
            self.assertEqual(result["pivotal"],[(2,3,5,7,11,13,17,19,23,29,31)[i]])
            self.assertEqual(result["counts"]["mixed"],1024)

    def test_insufficient(self):
        rows = [dict(mask=m,status="open",points=[]) for m in ORDER]
        r = lattice(rows)
        self.assertEqual(r["counts"]["unresolved"],2048)
        self.assertEqual(r["pivotal"],[])


if __name__=="__main__":
    unittest.main()
