"""Regression tests for finite folding, gas arithmetic, uncertainty witnesses and custody.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_fold214
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import pi
import unittest

import mpmath as mp
import numpy as np

from band214 import check
from budget214 import LIMIT, MENU, N, RHO, charges, norm2
from disc214 import classify, geometry, possible
from grade214 import compare, verdict
from shift212 import P, PROBES
from sparse214 import S
from verify_shift212 import relative


class FoldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = check("sparse.json")["rows"]
        cls.q = check("queue.json")
        cls.b = check("budget.json")
        cls.d = check("disc.json")
        cls.h = check("fold.json")["rows"]

    def test_custody(self):
        self.assertEqual([v["packet"] for v in self.v if v["abstained"]],[24])
        self.assertEqual(self.q["packet"],24)
        self.assertEqual([x["rank"] for x in self.q["tries"]],list(range(9,14)))
        self.assertIsNone(check("selection.json")["rows"][24])
        for key in ("matches","extra_matches"):
            pairs = check(key+".json")["matches"]["fixed"]["pairs"]
            self.assertEqual(len(pairs),33+int(key.startswith("extra")))
            self.assertEqual(24 in {p[1] for p in pairs},key.startswith("extra"))

    def test_filter(self):
        # Independent unequal signed samples, even and odd numbers of grid points.
        for n in (39,40,41,42,44):
            a = np.arange(-n,n+1)
            b = np.cos(a*.71)+np.sin(a*.03)
            s = .17+1.4j
            for k in (3,5,7):
                keep = a%k==0
                expected = k*np.dot(b[keep],np.exp(s*a[keep]/13))
                parts = [np.dot(b,np.exp(s*a/13+2j*pi*j*a/k)) for j in range(-(k//2),k//2+1)]
                self.assertLess(abs(sum(parts)-expected),2e-11)
                self.assertGreater(abs(sum(parts[1:])-expected),1e-6)

    def test_fold_balance(self):
        for v in self.h:
            raw = complex(*v["raw"])
            a,t = [[complex(*q) for q in v[k]] for k in ("denom","numer")]
            self.assertEqual(t[1],complex(*v["fold"]))
            self.assertLess(abs(sum(t)/sum(a)/raw-1),1e-9)
            self.assertGreater(abs((sum(t)-t[1])/sum(a)/raw-1),1e-5)

    def test_direct_product(self):
        # Rebuild all output products and both correction endpoints with 55 decimal digits.
        with mp.workdps(55):
            for d in [*self.v,self.q["addition"]["sparse"]]:
                if d["abstained"]:
                    continue
                r = mp.mpf(d["r"])
                base = mp.mpf("2.5")
                z = base+100j
                folded = z-1j*mp.mpf(d["omega"])
                def gamma(s):
                    return mp.power(mp.pi,s+1)/(mp.gamma((s+1+1j*r)/2)*mp.gamma((s+1-1j*r)/2))
                factor = gamma(z)/gamma(folded)
                for j,s in enumerate([*S[1:],folded]):
                    ratio = mp.mpc(1)
                    for p,u in zip(P,d["fit"]["weights"]):
                        if p>163:
                            break
                        x,y = mp.power(p,-base),mp.power(p,-mp.mpc(complex(s)))
                        ratio *= (1-u*x+x*x)/(1-u*y+y*y)
                        if j<7 and p in PROBES:
                            self.assertLess(abs(ratio-complex(*d["products"][str(p)][j])),2e-13)
                        if j==7 and p in (31,157):
                            k = "short" if p==31 else "primary"
                            self.assertLess(abs(factor*ratio/complex(*d["terms"][k])-1),3e-12)

    def test_charges(self):
        self.assertEqual(charges(),self.b["charges"])
        # Independent high precision sum as a check on the direction of rounding.
        with mp.workdps(50):
            vals = []
            for p in range(2,N+1):
                if any(p%q==0 for q in range(2,1+int(p**.5))):
                    continue
                x = mp.power(p,-2.5)
                c = mp.power(p,.125)+1
                lower = 1-c*x-x*x
                delta = mp.mpf("1e-6" if p<=31 else ".03")
                vals.append((p,2*delta*x/lower,2*x*(c+2*x)/lower))
            for cut in MENU:
                total = mp.fsum(a if p<=cut else b for p,a,b in vals)+mp.mpf(96)/11*mp.power(N,-1.375)
                hi = Q(self.b["charges"][str(cut)]["D"])
                gap = mp.mpf(hi.numerator)/hi.denominator-total/(1-total)
                self.assertGreater(gap,0)
                # sqrt rounding occurs before the omitted charge is multiplied
                # by about 2*c. Check both partial sums and allow 16 ticks per prime.
                self.assertLess(gap,mp.mpf(16)*len(vals)/10**18)
                saved = self.b["charges"][str(cut)]
                for label,exact in (("kept",mp.fsum(a for p,a,_ in vals if p<=cut)),
                                    ("omitted",mp.fsum(b for p,_,b in vals if p>cut)+
                                     mp.mpf(96)/11*mp.power(N,-1.375))):
                    z = Q(saved[label])
                    self.assertGreater(mp.mpf(z.numerator)/z.denominator,exact)

    def test_first_qualifying(self):
        for x in [*self.b["rows"],self.b["supplement"]]:
            if x["abstained"]:
                continue
            def qualified(p):
                c = x["candidates"][str(p)]
                amp = norm2(c["term"])/norm2(c["w"])
                return amp*Q(self.b["charges"][str(p)]["D"])**2 < (LIMIT/(1+LIMIT)-RHO)**2
            self.assertEqual(x["chosen"],next((p for p in MENU if qualified(p)),None))

    def test_open_boundary(self):
        # Internal tangency and external tangency have different outcomes.
        self.assertEqual(classify(4,9,1),"open")
        self.assertEqual(classify(4,10,1),"inside")
        self.assertEqual(classify(4,1,1),"outside")
        self.assertEqual(classify(0,1,1),"open")
        self.assertEqual(classify(1,1,0),"outside")
        self.assertEqual(classify(0,0,0),"outside")
        for p in ([1,0],[0,0],[1,1]):
            w = [1,0]
            self.assertEqual(classify(*geometry(p,w,Q(0),False))=="inside",p==w)

    def test_witness(self):
        for i in (8,33):
            f,d = self.v[i],self.d["rows"][i]
            self.assertEqual(d["uniform"]["menu"],"open")
            self.assertEqual(d["site"]["menu"],"fail" if i==8 else "pass")
            for k in ("toward","away"):
                t = d["witness"][k]["target"]
                self.assertEqual(bool(possible(f["products"],t)),k=="toward")
                self.assertLess(max(relative(a,b) for a,b in zip(f["forecasts"]["primary"],t)),LIMIT**2)
                self.assertTrue(any(relative(b,a)>Q(c)**2 for a,b,c in zip(f["forecasts"]["primary"],t,d["radii"])))

    def test_two_mesh_and_bad_premise(self):
        exact = [[1,0]]*7
        other = [*exact[:6],[Q(999,1000),0]]
        m = compare(exact,[exact,other])
        self.assertEqual(m["lost"],[False]*6+[True])
        v = verdict(dict(choice=157,answers={"quarter":"pass"}),m,[])
        self.assertEqual(v["quarter"]["actual"],"wrong_pass")
        self.assertEqual(v["quarter"]["credit"],"bad_premise")

    def test_strict_error(self):
        exact = [[1,0]]*7
        bound = [[1+Q(1,100000),0]]*7
        self.assertTrue(all(compare(bound,[exact,exact])["lost"]))


if __name__=="__main__":
    unittest.main()
