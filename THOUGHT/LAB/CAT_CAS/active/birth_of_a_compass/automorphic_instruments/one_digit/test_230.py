"""Exercise the spectral split, gain invariance, return timings, clipping and signed threshold.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest test_230
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention
"""

import ast
import json
from math import log,pi
import unittest

from flint import ctx,arb
import numpy as np

import angular229 as obs
from budget229 import basis
from clocks230 import full,plan,schedule,METHODS
from even230 import count
from follow230 import observe
from grade229 import audit
from peel227 import HERE
from picard230 import Odd,SEEDS,fold,odd
from verify230 import distances


def data(k):
    return json.loads((HERE/(k+"230.json")).read_bytes())


class TestPicard(unittest.TestCase):
    def test_independent_reference(self):
        imports = [n.module for n in ast.walk(ast.parse((HERE/"even230.py").read_text()))
                   if isinstance(n,ast.ImportFrom)]
        self.assertFalse(set(imports)&{"picard230","predict230","produce230","angular229"})
        self.assertEqual(tuple(r["seed"] for r in data("grade")["rows"]),SEEDS[1:])
        self.assertNotIn(SEEDS[0],str(data("grade")["rows"]))

    def test_symmetry(self):
        w = Odd(7,None,None)
        z = np.array([.16+.31j,.3+.41j,.351+.14j])
        for t,sign in ((1j*z,1),(-z,1),(z.conj(),-1),(1j*z.conj(),-1)):
            np.testing.assert_allclose(w.basis(t),sign*w.basis(z),atol=1e-13)
        a = np.arange(100).reshape(10,10)
        t = a-a.T
        self.assertEqual(odd(t,-5,3),-odd(t,5,3))
        self.assertEqual(odd(t,-3,5),odd(t,5,3))
        self.assertEqual(odd(t,5,5),0)
        self.assertEqual(odd(t,0,5),0)

    def test_inversion(self):
        p,y = fold(np.array([.12+.07j,3.12-1.93j]),.57)
        self.assertTrue(np.all(abs(p)**2+y**2>=1-2e-14))
        self.assertAlmostEqual(p[0],p[1])
        self.assertAlmostEqual(y[0],y[1])
        self.assertGreater(y[0],1)

    def test_divisors(self):
        self.assertEqual([count(a,b) for a,b in ((1,0),(1,1),(2,0),(2,1),(3,4),(5,0),(10,5))],
                         [1,2,3,2,3,4,6])

    def test_exchange(self):
        for a,b in ((1.1,-.7),(.4,.401),(-2,2)):
            x,y = 3+2j,1+5j
            self.assertEqual(abs(x-y),abs(y-x))
            s = a+b
            m = ((a*a-1)*b-(b*b-1)*a)/(a-b)
            self.assertAlmostEqual(1-m+s**2/4,((a-b)/2)**2)
            self.assertAlmostEqual((x-y)/(a-b),(y-x)/(b-a))

    def test_norm13(self):
        frozen = dict(obs.DESIGNS)
        for name in ("four","five","six"):
            with full(name) as key:
                self.assertEqual(len(obs.DESIGNS[key][0]),METHODS.index(name)+4)
            self.assertEqual(frozen,obs.DESIGNS)
            sites,k = schedule(name)
            t = np.array(sites)*pi/(30*log(5))
            for u in (3+2j,3-2j):
                z = np.exp(-12j*np.angle(u)-(6+1j*t)*log(abs(u)))
                np.testing.assert_allclose(z,z[0],rtol=0,atol=1e-15)
            L,z = obs.design(sites,k)
            np.testing.assert_allclose(L@z.real,np.eye(k),rtol=0,atol=1e-11)
            np.testing.assert_allclose(L.sum(axis=1),0,rtol=0,atol=1e-10)

    def test_shared_gain(self):
        for name in METHODS:
            L,z = obs.design(*schedule(name))
            y = -np.log(abs(1-z*1.84+z*z)).sum(axis=1)
            np.testing.assert_allclose(obs.decode(y,L,z),obs.decode(y+8,L,z),rtol=0,atol=1e-9)
            self.assertTrue(np.all(abs(obs.decode(1000*y,L,z))<=2))
        x,y = 1.234,1.194
        self.assertAlmostEqual(x,x/y*y)

    def test_orientation(self):
        reader = {n:obs.design(*schedule(n)) for n in METHODS}
        test = data("clocks")["sign"]
        h = test["error"]*100
        for sign in (-1,1):
            for delta,truth in ((h-1,0),(h,0),(h+1,sign)):
                v = [0]*31+[sign*delta]
                self.assertEqual(observe(v,reader,test)["pred"]["choice"],truth)
        panels = data("measure")["panels"]
        self.assertEqual(panels["fresh"]["sign"]["open"],[21])
        for d in panels.values():
            self.assertFalse(d["sign"]["wrong"] or d["sign"]["missed_large"])

    def test_box_rounding(self):
        self.assertEqual(distances("-0.000000000001",(-2,0)),(0,1))
        self.assertEqual(distances("0.000000000003",(-4,1)),(2,7))

    def test_interval_decode(self):
        # Replay every forecast with the real quadratic and Arb, including clipping.
        d = data("follow")
        budgets = data("clocks")["designs"]
        with ctx.workprec(192):
            start = 0
            for name in METHODS:
                sites,k = plan(name)
                ops = basis(sites,k)
                for r in [x for pair in d["pairs"] for x in pair]+d["fresh"]:
                    logs = r["logs"][start:start+len(sites)]
                    for label,e in (("clean",0),("plus",1),("minus",-1)):
                        diff = [arb(v*e*95)/10**7 for v in budgets[name]["direction"]]
                        exact = audit(logs,diff,ops)
                        for s,x in zip(r["pred"][name][label],exact,strict=True):
                            self.assertTrue(abs(arb(s)-x)<arb("1e-10"),(name,label,s,x))
                start += len(sites)
            self.assertEqual(start,30)


if __name__=="__main__":
    unittest.main()
