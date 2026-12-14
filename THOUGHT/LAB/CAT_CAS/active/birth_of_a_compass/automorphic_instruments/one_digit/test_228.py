"""Regression checks for the simultaneous observer and the independent grades.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest test_228
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import unittest
import json
from fractions import Fraction as F
import numpy as np
from collocate228 import seeds
from hecke228 import translates, BASE
from joint228 import CASES,HIGH,P,Q,operators,window,estimate,PACKETS
from peel227 import HERE, SCALE, digest
from bias228 import pair


def load(k):
    return json.loads((HERE/(k+"228.json")).read_bytes())


class TestJoint(unittest.TestCase):
    def test_lengths(self):
        self.assertEqual([len(window(*args)) for args in CASES.values()],[31678,7918,1978])
        self.assertEqual(len(Q),48)
        self.assertEqual(Q[1:39],P)
        self.assertEqual(len(seeds()),5)

    def test_exact_window_and_power(self):
        a,m = CASES["short"]
        R,D,_ = operators(a,m)
        t = np.arange(R.shape[1])*(2*np.pi/a)
        B = np.cos(np.outer(np.log(Q),t))/np.array(Q)[:,None]**1.4
        np.testing.assert_allclose(R@B.T,np.eye(len(Q)),atol=1e-10,rtol=0.)
        n = np.array([Q[i]**k for i,k in HIGH])
        powers = np.cos(np.outer(np.log(n),t))/n[:,None]**1.4
        np.testing.assert_allclose(R@powers.T,D,atol=1e-10,rtol=0.)

    def test_short_measures_only(self):
        ops = operators(*CASES["short"])
        for name,d in load("joint")["rows"].items():
            readings = (HERE/name).read_bytes().splitlines()
            y = np.array([int(k)/SCALE for k in readings[0:3955:2]])
            result = estimate(y,ops)
            for k,v in result.items():
                self.assertEqual([format(x,".12f") for x in v],d["short"][k])

    def test_uniform_bound(self):
        c = load("bound")["certificate"]
        self.assertLess(c["maxima"][-1],26195*10**6)
        self.assertEqual(c["coordinates"][np.argmax(c["steps"][-1][:38])],149)
        sig = operators(*CASES["short"])[0][Q.index(149)]
        self.assertEqual(digest(bytes(2 if x>0 else 0 for x in sig)),c["signs"])

    def test_tail_bracket(self):
        obj = load("tail")
        self.assertEqual(obj["primes"],list(P))
        self.assertEqual([d["limit_ppb"] for d in obj["full"]],[10000,13370])
        old = load("bound")["certificate"]
        counted = obj["count_only"]["radii"]
        for i,u in enumerate(obj["full"][0]["radii"]):
            self.assertLessEqual(u,counted[i])
            self.assertLessEqual(counted[i],old["steps"][-1][i]+2)
        self.assertLess(max(obj["full"][-1]["radii"]),3*10**10)

    def test_prime_power_count(self):
        from math import comb, log, isqrt
        for j in range(1,10):
            n = 2**j
            t = F(0)
            for p in range(2,2*n+1):
                if any(p%i==0 for i in range(2,isqrt(p)+1)):
                    continue
                d,k = p,1
                while d<=2*n:
                    if d>n:
                        self.assertEqual(2*n//d-2*(n//d),1)
                        t += F(1,k)
                    k += 1
                    d *= p
            self.assertLessEqual(float(t)*log(n),log(comb(2*n,n)))
            self.assertLessEqual(t*j,2*n)

    def test_explicit_product_failure(self):
        # Complex product and the actual floating estimator, independent of
        # the real log formula and interval propagation used by tail228.
        d = load("tail")["witness"]
        self.assertEqual((d["prime"],d["limit_ppb"]),(149,13450))
        ops = operators(*CASES["short"])
        sign = np.sign(ops[0][Q.index(149)])
        s = 1.4+2j*np.pi*np.arange(1978)/66
        L = np.ones(len(s),dtype=complex)
        for q in Q[1:]:
            v = q**(-s)
            L *= (1+q**-5)/((1-1j*v)*(1+1j*v))
        y = abs(L)
        z = y/(1+sign*d["bias_per_1e10"]/10**10)
        self.assertLess(max(abs(y-z)/z),d["limit_ppb"]/10**9)
        a = estimate(np.log(z),ops)["joint"]
        x = abs(a[P.index(149)])
        self.assertGreater(x,.03)
        self.assertAlmostEqual(x,d["lower"]/10**12,places=9)

    def test_bad_transcript(self):
        ops = operators(*CASES["short"])
        for v in (np.zeros(1977),np.full(1978,np.nan)):
            with self.assertRaises(ValueError):
                estimate(v,ops)

    def test_hecke_points(self):
        for p in P:
            pts = list(translates(p,BASE))
            self.assertEqual(len(pts),p+1)
            for x,y,d in pts:
                self.assertTrue(y>0 and 2*abs(x)<=d and y*y+x*x>=d*d)

    def test_grades(self):
        s = load("score")
        self.assertTrue(all(s["claims"].values()))
        self.assertGreater(F(s["ratio_lower"]),4783)
        self.assertEqual(sum(s["moves"].values()),190)
        self.assertTrue(all(s["stats"][k]["joint"]["misses"]==0 for k in s["stats"]))
        self.assertGreater(s["stats"]["short"]["linear"]["misses"],0)

    def test_thresholds(self):
        s,h = load("bias"),load("hecke")
        d = load("crossover")["groups"]["new"]
        for i,(key,name) in enumerate(zip((11,13,14,16,17),PACKETS,strict=True)):
            truth = h["rows"][i]["values"][P.index(127)]/h["scale"]
            r = d["by_id"][str(key)]
            def gain(u):
                a,b = pair(s["curve"],s["rows"][name],u)
                return abs(a-truth)-abs(b-truth)
            self.assertGreater(gain(r["sign"]*(r["lower"]-1)*1e-7),0)
            self.assertLess(gain(r["sign"]*(r["upper"]+1)*1e-7),0)
            self.assertGreater(gain(-10*r["sign"]),0)

    def test_nuisance_columns(self):
        q = list(Q)
        self.assertTrue(all(j<len(q) and q[j]**k<=1024 for j,k in HIGH))
        self.assertEqual(len(set(q[j]**k for j,k in HIGH)),len(HIGH))
        self.assertTrue({32,49,81,121,125,128,169,1024}<={q[j]**k for j,k in HIGH})


if __name__=="__main__":
    unittest.main()
