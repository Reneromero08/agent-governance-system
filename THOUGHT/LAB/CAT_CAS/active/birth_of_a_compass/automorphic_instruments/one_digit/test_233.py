"""Check lattice samples, collisions, threshold ties and calibration failures.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest test_233
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

from copy import deepcopy
from fractions import Fraction as Q
import json
from math import log
import unittest

import numpy as np

from blind233 import standard,sign,apply
from budget229 import representatives
from certify233 import unpack,evaluate,model
from grade233 import grade_sign,grade
from instrument233 import budget
from lattice229 import parameters
from peel227 import HERE


def data(key):
    return json.loads((HERE/(key+"233.json")).read_bytes())


class TestAnchor(unittest.TestCase):
    def test_producer(self):
        # Direct finite Gaussian Euler factors, evaluated independently
        # of the lattice producer on all fresh states and the standards.
        p = data("panel")
        sites = p["alice"]+p["bob"]
        z = np.array([complex(a,b) for a,b in representatives(64)])
        n,t = np.array([(4*m,h/1000) for h,m in sites]).T
        m = np.exp(-1j*np.outer(n,np.angle(z))-np.outer(6+1j*t,np.log(abs(z))))
        def compare(power,freq,g,row,M):
            x = 2*np.cos(power*np.angle(z)+freq*np.log(abs(z)))
            expected = g*log(2)-np.log(abs(1-x*M+M*M)).sum(axis=1)
            self.assertLess(max(abs(expected-np.array(row)/10**14)),3e-7+1/(64**4*(1-65.**-6)))
        for (l,k,g),v in zip(parameters(p["seed"]),p["fresh"],strict=True):
            compare(l+576,k/32,g,v,m)
        idx = [*range(8),sites.index([50,-1]),sites.index([50,1])]
        for (l,v),row in zip([(4,1),(-4,1),(0,0)],p["anchors"],strict=True):
            compare(l,v,0,row,m[idx])

    def test_tie(self):
        self.assertEqual(sign(3,3),0)
        self.assertEqual(sign(-3,3),0)
        self.assertEqual(standard([200,200]),(0,0))
        self.assertEqual(grade_sign(-1,-2,0),"open")
        self.assertEqual(grade_sign(0,-2,-1),"silent")
        self.assertIsNone(apply([[1,1,1]],0))

    def test_distinct_angles(self):
        with self.assertRaises(ValueError):
            budget(50,(2,1),[(17,10)])
        with self.assertRaises(ValueError):
            budget(50,(2,1),[(1,1),(1,2)])

    def test_tamper(self):
        row = data("cover")["rows"][0]
        bad = row[:]
        bad[5] = 2000001
        with self.assertRaises(ValueError):
            unpack(bad)
        seed,v = unpack(row)
        matrix,_,_ = model()
        self.assertTrue(evaluate(matrix,seed,v)[0])
        with self.assertRaises(ValueError):
            evaluate(matrix,seed,[v[0]]+[0]*(len(v)-1))

    def test_signs(self):
        # Independent integer calculation, neither reader is invoked.
        p,b,inst = data("panel"),data("blind"),data("instrument")
        for logs,obs in zip(p["fresh"],b["groups"]["fresh"],strict=True):
            val = {tuple(k):x for k,x in zip(p["bob"],logs[8:],strict=True)}
            for z,d in zip(obs["bob"][1]["corrected"][0],inst["bob"],strict=True):
                t = d["height"]
                x = sum(Q(w,10**12)*Q(val[t,-m]-val[t,m],2*10**14) for m,w in d["row"])
                lim = Q(d["bounds"]["radius"],10**18)
                price = Q(d["bounds"]["pressure"],10**18)
                self.assertEqual(z[0],round(x*10**12))
                for v,r in zip(z[1:],(lim,lim+price),strict=True):
                    self.assertEqual(v,0 if -r<=x<=r else (1 if x>0 else -1))

    def test_fault_after_anchor(self):
        p = deepcopy(data("blind")["groups"]["fresh"])
        p[0]["bob"][1]["corrected"][0] = p[0]["bob"][1]["raw"]
        with self.assertRaises(ValueError):
            grade(p,data("grade")["refs"]["fresh"],data("instrument"))

    def test_full_gap(self):
        v = data("horizon")["rows"][3]
        self.assertEqual((v["prime"],v["height"]),([5,2],50))
        self.assertEqual(v["honest"]["gap"],4*10**9)
        self.assertLess(v["honest"]["cost"],69*10**11)
        self.assertLess(v["promise"]["upper"],3*10**18)

    def test_intersection(self):
        merged = data("correlate")["refs"]["primary"]
        for name in ("grade","refine"):
            for a,b in zip(merged,data(name)["refs"]["primary"],strict=True):
                for key in ("triple","gaps"):
                    for (s,t),(x,y) in zip(a[key],b[key],strict=True):
                        self.assertTrue(x<=s<=t<=y)


if __name__=="__main__":
    unittest.main()
