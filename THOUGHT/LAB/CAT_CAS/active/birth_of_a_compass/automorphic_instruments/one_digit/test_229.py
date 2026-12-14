"""Independent numerical controls on phase, sign, support, measurement count and omitted modes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest test_229
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes
"""

import json
from math import log,pi,sqrt
import unittest

import numpy as np
import angular229 as obs
from budget229 import representatives,H
from identify229 import classify
from lattice229 import parameters
from peel227 import HERE
from symmetric229 import nuisance,solve,C


def load(name):
    return json.loads((HERE/(name+"229.json")).read_bytes())


class TestAngular(unittest.TestCase):
    def test_sites(self):
        self.assertEqual(obs.DESIGNS["eight"][0][:4],obs.RETURN)
        for name,(sites,k) in obs.DESIGNS.items():
            L,z = obs.design(sites,k)
            self.assertEqual(len(set(sites)),len(sites))
            np.testing.assert_allclose(L@z.real,np.eye(k),rtol=0,atol=1e-10)
            np.testing.assert_allclose(L.sum(axis=1),0,atol=1e-9)
            if name!="half":
                np.testing.assert_allclose(z[3,1:3],z[0,1:3],atol=1e-16)

    def test_no_missing_modes(self):
        # Independently use a rational sieve for the inert and split decisions.
        flags = [0,0]+[1]*(2*H*H-1)
        for j in range(2,2*H*H+1):
            if flags[j]:
                for i in range(2*j,len(flags),j):
                    flags[i] = 0
        modes = {(a,b) for a in range(1,H+1) for b in range(-a+1,a+1)
                 if flags[a*a+b*b] or (b==0 and flags[a] and a%4==3)}
        actual = representatives(H)
        self.assertEqual(len(actual),698)
        self.assertEqual(set(actual),modes)

    def test_lattice_vs_product(self):
        r = load("readings")
        p = np.array([complex(*q) for q in representatives(H)])
        t = np.array(r["sites"])*pi/(60*log(sqrt(5)))
        z = np.exp(-12j*np.angle(p)-(6+1j*t[:,None])*np.log(abs(p)))
        err = 0.
        for (l,m,g),logs in zip(parameters(r["seed"]),r["rows"],strict=True):
            c = 2*np.cos(l*np.angle(p)+(m/32)*np.log(abs(p)))
            logmag = g*log(2)-np.log(abs(1-c*z+z*z)).sum(axis=1)
            err = max(err,max(abs(logmag-np.array(logs)/obs.TICKS)))
        self.assertLess(err,3e-7+1/(H**4*(1-(H+1.)**-6)))

    def test_log_translation(self):
        logs = np.array(load("readings")["rows"][3])/obs.TICKS
        for key in ("return","eight"):
            L,z = obs.design(*obs.DESIGNS[key])
            y = logs[:len(z)]
            np.testing.assert_allclose(obs.decode(y,L,z),obs.decode(y+17,L,z),atol=1e-10,rtol=0)

    def test_grading(self):
        d = load("grade")
        self.assertEqual(len(d["centers"]),48)
        self.assertEqual(len(d["results"]["return"]["misses"]),90)
        for k in ("eight","eight_minus","eight_plus"):
            self.assertEqual(d["results"][k]["count"],144)
            self.assertEqual(d["results"][k]["misses"],[])
            self.assertLess(d["results"][k]["peak"],load("budget")["cases"]["eight"]["peak"]*1000)

    def test_folded_return(self):
        w = load("fault")["witnesses"]["seventh"]
        self.assertLess(w["relative"][-1][1]/1e18,5e-6)
        self.assertGreater(w["target_gap_floor"]/1e18,.11)
        self.assertAlmostEqual(1-np.cos(2*pi*log(128/125)/log(5)),
                               load("fault")["returns"]["7"]["contrast"][0]/1e18)

    def test_nested_error(self):
        # Include projection to the endpoints in the two worst bias directions.
        for x in np.linspace(-2,2,53):
            v = nuisance(x,C)
            for sign in (-1,1):
                e = sign*np.array([-1.,1.,-1.,1.])/99999
                d,_,_ = solve(v+e)
                loss = nuisance(d,C)-v
                effective = e[0]+loss[1]-loss[0]
                self.assertLessEqual(abs(effective),1/99999+1e-14)

    def test_not_a_detector(self):
        d = load("symmetric")["optional"]
        self.assertGreater(abs(d["null_weight"][0]/1e18),.02)
        self.assertLess(max(e[1] for e in d["relative"]),10**4)
        self.assertGreater(d["second_return"][0],10**16)

    def test_inert_cancellation(self):
        p = np.array([1+1j,3,7,11,19,23])
        t = 2*pi/(3*log(sqrt(5)))
        c = np.linspace(-2,2,len(p))
        def f(t):
            z = np.exp(-12j*np.angle(p)-(6+1j*t)*np.log(abs(p)))
            return abs(1-c*z+z*z)
        np.testing.assert_allclose(f(t),f(-t),atol=1e-15,rtol=0)

    def test_identification_scope(self):
        for k in ([1,2],[1,9],[1,8,19]):
            t = np.array(k)
            self.assertEqual(classify(t,np.zeros(len(k)),0),{None,(3,0),(3,2),(3,-2)})
            self.assertEqual(classify(t,np.zeros(len(k)),.4),{None})
            self.assertEqual(classify(t,np.full(len(k),.03),0),{(1,1)})

    def test_reject_bad_lengths(self):
        with self.assertRaises(ValueError):
            obs.forecast([0]*7)
        L,z = obs.design(*obs.DESIGNS["eight"])
        with self.assertRaises(ValueError):
            obs.decode(np.full(8,np.inf),L,z)


if __name__=="__main__":
    unittest.main()
