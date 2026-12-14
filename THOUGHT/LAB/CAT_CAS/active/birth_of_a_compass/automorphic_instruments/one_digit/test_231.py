"""Independent checks of channel ordering, tail terms, calibration and the height interval.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest test_231
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
from math import log,pi,sin
import unittest

import numpy as np
from flint import ctx

from alias231 import CASES as COLLISIONS
from angular229 import decode
from budget229 import representatives,H
from drift231 import CHANNELS,CASES,CAP,PARTS,points,reader,parity,error
from lattice229 import parameters
from panel231 import layout
from peel227 import HERE


def read(name):
    return json.loads((HERE/(name+"231.json")).read_bytes())


def poles(sites):
    n,t = np.array([(n,float(t)) for n,t in sites]).T
    p = np.array([complex(*q) for q in representatives(H)])
    z = np.exp(-np.outer(6+1j*t,np.log(abs(p)))-1j*np.outer(n,np.angle(p)))
    return p,z


class TestClock(unittest.TestCase):
    def test_prime_product(self):
        # The panel's two lattice sums do not factor. Compare to a direct product.
        panel = read("panel")
        with ctx.workprec(192):
            sites,index = layout()
        self.assertEqual(index,panel["index"])
        p,z = poles(sites)
        self.assertEqual(len(p),698)
        peak = 0
        for j,((l,m,g),obs) in enumerate(zip(parameters(panel["seed"]),panel["fresh"],strict=True)):
            self.assertEqual(l+192,4*(49+j))
            x = 2*np.cos((4*j+196)*np.angle(p)+(m/32)*np.log(abs(p)))
            vals = g*log(2)-np.log(abs(1-z*x+z*z)).sum(axis=1)
            peak = max(peak,max(abs(vals-np.array(obs)/10**14)))
        self.assertLess(peak,3e-7+1/(H**4*(1-(H+1.)**-6)))

    def test_registered_positions(self):
        p = read("panel")
        with ctx.workprec(192):
            sites,index = layout()
        self.assertEqual(len(sites),117)
        self.assertEqual(index,p["index"])
        for k in ("compact","wide","four"):
            idx = index[k]
            self.assertEqual(len(set(map(tuple,idx["jitter"]))),16)
            self.assertEqual(len(set(map(tuple,idx["common"]))),2)
        self.assertEqual(index["compact"]["common"],index["compact"]["contrast"])
        self.assertTrue(all(e%4==0 for e,_ in sites))

    def test_prior_wave_shared(self):
        panel = read("panel")
        prior = json.loads((HERE/"follow230.json").read_bytes())
        for pair,prev in zip(panel["pairs"],prior["pairs"],strict=True):
            for v,old in zip(pair,prev,strict=True):
                for k,offset in (("four",0),("neon",15)):
                    for j,i in enumerate(panel["index"][k]["clean"][0]):
                        self.assertLessEqual(abs(v[i]-old["logs"][j+offset]),1)

    def test_annihilator(self):
        for k in CHANNELS:
            sites,n = points(k)
            self.assertTrue(parity(sites))
            L,z = reader(sites,n)
            np.testing.assert_allclose(L[1:]@np.array([.43,.43,-1.7,-1.7]),0,atol=1e-11)
            np.testing.assert_allclose(L@z.real,np.eye(3),atol=1e-12)
            self.assertGreater(abs(L[1:]@np.array([.43,.40,-1.7,-1.7])).max(),.1)
            for x in (-2.,.3,2.):
                h = -np.log(abs(1-z[:,0]*x+z[:,0]**2))
                np.testing.assert_allclose(L[1:]@h,0,atol=1e-11)

    def test_scale_and_jitter(self):
        for name,b in read("drift")["tables"].items():
            for kind,v in b["thresholds"].items():
                p = v["ppb"]
                self.assertLessEqual(max(error(b,p,kind)),CAP)
                self.assertGreater(max(error(b,p+1,kind)),CAP)
                self.assertEqual(error(b,0,kind),b["base"])
            self.assertTrue(all(a<=c for a,c in zip(b["common"],b["independent"],strict=True)))
            with self.assertRaises(ValueError):
                error(b,-1,"common")
        self.assertEqual(set(read("drift")["tables"]),set(CASES))

    def test_drift_derivative(self):
        # A direct logarithmic finite difference tests the sign of the clock derivative.
        for name in ("four","compact","wide","neon"):
            sites,n = points(name)
            p,z = poles(sites)
            x = 1.9*np.sin(np.arange(len(p))+1.)
            t = np.array([float(t) for _,t in sites])
            dt = np.outer(t,np.log(abs(p)))
            pred = (dt*(z*(x-2*z)/(1-z*x+z*z)).imag).sum(axis=1)
            def eval_at(e):
                v = z*np.exp(-1j*e*dt)
                return -np.log(abs(1-v*x+v*v)).sum(axis=1)
            d = 1e-7/max(1,max(abs(t))/100)
            np.testing.assert_allclose((eval_at(d)-eval_at(-d))/(2*d),pred,atol=5e-7,rtol=1e-6)

    def test_two_worlds(self):
        sites,k = points("four")
        for name,(ppb,pattern,a,b,signs) in COLLISIONS.items():
            mid = np.array(read("alias")["collisions"][name]["log_midpoints"])/1e12
            self.assertGreater(abs(float(a[2])-float(b[2])),.06)
            for e,head in ((1,a),(-1,b)):
                p,z = poles([(n,t*(1+e*j*ppb/PARTS)) for (n,t),j in zip(sites,pattern,strict=True)])
                vals = np.zeros(len(p))
                vals[:k] = head[:k]
                vals[k:k+len(signs)] = [2*e if c=="+" else -2*e for c in signs]
                y = float(head[-1])-np.log(abs(1-z*vals+z*z)).sum(axis=1)
                self.assertLess(max(abs(np.expm1(y-mid))),1e-5)

    def test_height_witness(self):
        r = 1/125
        phase = np.linspace(0,2*pi,4001)
        def diff(t,c):
            v = r*np.exp(-1j*(phase+t*log(5)/2))
            return np.log(abs(1+c*v+v*v)/abs(1-c*v+v*v))
        lo = .025885
        self.assertLess(max(abs(diff(lo,.0300001)-diff(-lo,.0300001)))/2,log(1.00001))
        self.assertLess(max(abs(diff(0,1.99)-diff(-0.,1.99))),1e-14)

    def test_four_ideal_contrasts(self):
        r = 1/125
        delta = .025912*log(5)/2
        phi = np.array([1.5*pi+delta,pi/2+delta,pi/2-delta,1.5*pi-delta])
        a = np.cos(delta+phi)
        b = np.cos(delta-phi)
        s = sin(2*delta)
        np.testing.assert_allclose(a,[s,-s,0,0],atol=1e-15)
        np.testing.assert_allclose(b,[0,0,s,-s],atol=1e-15)
        xs = np.linspace(-2,2,1001)
        def slope(u):
            z = r*np.exp(1j*np.arccos(u))
            return (z/(1-xs*z+z*z)).real
        self.assertGreater(.03*min(slope(s)-slope(-s))/2,1/99999+5e-11)

    def test_gain_mismatch(self):
        # A separate gain on each channel can absorb every coefficient change.
        L,z = reader(*points("compact"))
        a = 1/abs(1-z*np.array([.3,1.,-1.7])+z*z).prod(axis=1)
        b = 1/abs(1-z*np.array([.3,-1.7,1.])+z*z).prod(axis=1)
        self.assertGreater(np.ptp(a/b),.01)
        np.testing.assert_allclose(b*(a/b),a,atol=1e-14)
        np.testing.assert_allclose(decode(np.log(a),L,z),decode(np.log(a)+3,L,z),atol=1e-10)


if __name__=="__main__":
    unittest.main()
