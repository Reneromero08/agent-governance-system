"""Regression tests for the anonymous observer and the separate wave calculation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest test_227
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import json
from fractions import Fraction as Q
import unittest

import numpy as np
from flint import acb, arb, ctx

import wave227 as wave
from reflect227 import M, DEN, reduce_point
from peel227 import (P, PACKETS, HERE, SCALE, grid, overtones, predict, digest)
from verify227 import assess
from harmonic224 import harmonic


def load(name):
    return json.loads((HERE/name).read_bytes())


class Wave(unittest.TestCase):
    def test_reflection_points(self):
        for j in range(1,M//2):
            x,y,d = reduce_point(j)
            self.assertGreaterEqual(x*x+y*y,d*d)
            self.assertLessEqual(2*abs(x),d)
            self.assertGreaterEqual(y*DEN,d)

    def test_analytic_limits(self):
        with ctx.workprec(256):
            for s in (arb(7)/5,arb(5)/2):
                for cutoff,cap in ((300,"1e-50"),(1510,"2e-15")):
                    b = wave.bounded(s,cutoff)
                    self.assertTrue(all(x>0 for x in b) and sum(b)<arb(cap))

    def test_residue_offsets(self):
        with ctx.workprec(96):
            f = [acb(0)]*(1+wave.MAX+wave.K//wave.STRIDE)
            f[0],f[-1],f[wave.K//wave.STRIDE] = acb(2),acb(3),acb(5)
            g = [acb(i+1) for i in range(2*wave.K+1)]
            out = dict(wave.convolve(f,g))
            for j in (0,1,2,3,4,wave.K,wave.K+1,wave.COUNT-1):
                direct = sum(f[i]*g[2*wave.K+j-wave.STRIDE*i]
                             for i in (0,wave.K//wave.STRIDE,len(f)-1)
                             if 0<=2*wave.K+j-wave.STRIDE*i<=2*wave.K)
                self.assertEqual(out[j],direct)

    def test_scale_and_identity(self):
        with ctx.workprec(192):
            p = arb.pi()
            for r in (arb(10),arb(19)):
                for t in (arb(0),arb(3),arb(1100)):
                    a = wave.completed(r,10,t)
                    b = wave.completed(r,10,-t)
                    self.assertTrue(b.overlaps(acb(0,1)*(-p*t).exp()*a.conjugate()))


class Observer(unittest.TestCase):
    def test_direct_overtones(self):
        t = np.array([0.,.2,11.,44.])
        raw = np.array([1.5,-1.1,2.001,-1.96])
        s = sum(harmonic(x,k)/k/q**(1.4*k)*np.cos(k*t*np.log(q))
                for q,x in zip(P,raw) for k in range(2,81))
        np.testing.assert_allclose(overtones(t,raw),s,atol=1e-13,rtol=0)

    def test_reject(self):
        design = grid(1)
        for value in (np.nan,np.inf):
            with self.assertRaises(ValueError):
                predict(np.full(len(design[0]),value),design)
        with self.assertRaises(ValueError):
            predict(np.zeros(100),design)
        with self.assertRaises(ValueError):
            overtones(design[0],np.array([3,0,0,0]))

    def test_permutation(self):
        pred = load("peel227.json")
        d = grid(20)
        for name in reversed(PACKETS):
            raw = (HERE/name).read_bytes()
            self.assertEqual(digest(raw),pred["sources"][name])
            logs = np.array([int(k)/SCALE for k in raw.splitlines()[:len(d[0])]])
            self.assertEqual(predict(logs,d),pred["rows"][name]["prefix"])

    def test_gate_blind(self):
        pred,audit = load("peel227.json"),load("audit227.json")
        for label,n in (("clean",19),("prefix",24),("plus",0),("minus",0)):
            rows = list(assess(pred,audit,label))
            self.assertEqual(len(rows),266)
            self.assertEqual(sum(v[-1] for v in rows),n)
            for _,_,_,x,y,r,flag in rows:
                self.assertEqual(flag,all(abs(t-x)>abs(t-y) for t in (y-r,y+r)))

    def test_reversal(self):
        pred = load("peel227.json")["rows"]
        ref = load("references227.json")["rows"]
        j = P.index(127)
        for name,v in pred.items():
            z = Q(ref[name]["release"][j])
            def gain(label):
                return abs(Q(v[label]["raw"][j])-z)-abs(Q(v[label]["full"][j])-z)
            self.assertGreater(gain("clean"),Q(1,10**6))
            self.assertLess(gain("plus")*gain("minus"),0)


if __name__=="__main__":
    unittest.main()
