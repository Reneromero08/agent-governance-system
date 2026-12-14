"""Regression tests for the finite angular band, orientation and query tradeoff.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest test_232
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
import unittest
from copy import deepcopy
from math import log

import numpy as np
from flint import ctx
from bound232 import unpack,witness
from budget229 import representatives
from lattice229 import parameters
from panel232 import layout
from match232 import matches
from peel227 import HERE


def data(key):
    return json.loads((HERE/(key+"232.json")).read_bytes())


class TestBand(unittest.TestCase):
    def test_product(self):
        # The registered producer sums over Gaussian integers. Check every
        # reading against separate Gaussian-prime Euler factors.
        panel = data("panel")
        with ctx.workprec(192):
            sites,index = layout(data("search")["rows"])
        self.assertEqual(len(sites),241)
        self.assertEqual(index,panel["index"])
        n,t = np.array([(n,float(t)) for n,t in sites]).T
        p = np.array([complex(a,b) for a,b in representatives(64)])
        z = np.exp(-1j*np.outer(n,np.angle(p))-np.outer(6+1j*t,np.log(abs(p))))
        for j,((l,m,g),obs) in enumerate(zip(parameters(panel["seed"]),panel["fresh"],strict=True)):
            self.assertEqual(l+384,388+4*j)
            x = 2*np.cos((l+384)*np.angle(p)+(m/32)*np.log(abs(p)))
            actual = g*log(2)-np.log(abs(1-x*z+z*z)).sum(axis=1)
            self.assertLess(max(abs(actual-np.array(obs)/10**14)),3e-7+1/(64**4*(1-65.**-6)))

    def test_one_tick_imbalance(self):
        d = deepcopy(data("search")["rows"][0])
        d["row"][0][1] += 1
        with self.assertRaises(ValueError):
            unpack(d)

    def test_bad_pair(self):
        d = data("search")["rows"][1]
        d["pair"].reverse()
        with self.assertRaises(ValueError):
            unpack(d)

    def test_gap_equality_is_insufficient(self):
        d = data("search")["rows"][1]
        d["weights"][0] = 30000000000
        with self.assertRaises(ValueError):
            witness(d)

    def test_nonlinear_witness(self):
        # Independent floating point check between the certified endpoints.
        for row in data("search")["rows"]:
            m = np.arange(1,row["hidden"]+1)
            p = np.array([complex(a,b) for a,b in representatives(36) if b>0 and a>1])
            q = np.exp(-4j*np.outer(m,np.angle(p)))
            y = np.array(row["weights"])/1e12
            for a in (.1,.25,.5,.9,.999999):
                t = row["through"]*a/1e6
                v = np.exp((-6-1j*t)*np.log(abs(p)))
                def gap(z):
                    return np.log(abs((1+y*z+z*z)/(1-y*z+z*z))).sum(axis=1)
                h = (gap(v*q)-gap(v*q.conj()))/2
                self.assertLess(np.expm1(max(abs(h))),1e-5)

    def test_reflection(self):
        for groups in data("blind")["predictions"].values():
            for cases in groups.values():
                for clean,*_,reverse in cases:
                    self.assertEqual(clean[1:],reverse[:0:-1])

    def test_gain(self):
        p = data("panel")
        for k,ids in p["index"].items():
            v = [[row[j]+i*10**13 for j in ids] for i,row in enumerate(p["fresh"])]
            self.assertEqual(matches(v),data("match")["results"][k]["fresh"])

    def test_duplicate_identity(self):
        with self.assertRaises(ValueError):
            matches([[1,2],[3,4]])

    def test_sparse(self):
        # Check the signed filters directly on a different truncation.
        rng = np.random.default_rng(232)
        p = np.array([complex(a,b) for a,b in representatives(37)])
        for k,group in data("sparse")["results"].items():
            for t,cell in group.items():
                for r in cell["trials"]:
                    if not r["passed"]:
                        continue
                    m = np.array(r["m"])
                    self.assertEqual(len(m),int(k))
                    Q = np.array(r["rows"])/1e12
                    z = np.exp(-4j*np.outer(m,np.angle(p))-(6+int(t)*1e-6j)*np.log(abs(p)))
                    np.testing.assert_allclose(Q@z[:,1:3].real,np.eye(2),atol=1e-9)
                    for _ in range(3):
                        a = rng.choice([-2.,2.],size=len(p))
                        y = 1.7-np.log(abs(1-z*a+z*z)).sum(axis=1)-np.log1p(1e-5*np.sign(Q[0]))
                        x = np.zeros(2)
                        w = z[:,1:3]
                        for _ in range(12):
                            correction = (np.log(abs(1-x*w+w*w))+x*w.real).sum(axis=1)
                            x = np.clip(Q@(y+correction),-2,2)
                        self.assertLess(max(abs(x-a[1:3])),.03)


if __name__=="__main__":
    unittest.main()
