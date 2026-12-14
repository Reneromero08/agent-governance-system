"""Test queries, associations, combinations and blind transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest test_235
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch
"""

import math
from itertools import product,permutations,combinations
from collections import Counter
import unittest

import numpy as np

from grade235 import order,hashword
from grade233 import grade_sign
from blind234 import balances
from bound235 import load
from budget229 import representatives
from read235 import first,public_coin,verdict,run_path,SHELL,matching,extend,sign


class Joint(unittest.TestCase):
    def test_independent_factors(self):
        # Compare all log ratios with separate finite Euler products. No
        # site list, lattice sums, character labels or gains from generator.
        panel = load("panel235.json")
        z = np.array([complex(a,b) for a,b in representatives(64)])
        log,ang = np.log(abs(z)),np.angle(z)
        def matrix(sites):
            n,t = np.array(sites).T
            return np.exp(-1j*np.outer(n,ang)-np.outer(6+1j*t,log))
        def compare(row,M,power,freq):
            x = 2*np.cos(power*ang+freq*log)
            expected = -np.log(abs(1-x*M+M*M)).sum(axis=1)
            err = expected-np.array(row)/10**14
            self.assertLess(np.ptp(err),2*(3e-7+1/(64**4*(1-65.**-6))))
        t = 66*math.pi/math.log(5)
        for side,(letter,sites) in enumerate((("a",[(128,48.993),(93,t),(77,t),(125,t)]),
                                              ("b",[(4,48.789),(157,t),(74,t),(80,t)]))):
            M = matrix([(4*m*s,h) for m,h in sites for s in (-1,1)])
            for j,group in enumerate(panel["triple"]):
                u,v = (1+int(hashword("coeff",j)[i:i+4],16)%128 for i in (0,4))
                f,g = 4*math.pi*u/math.log(13),4*math.pi*v/math.log(5)
                for i,row in zip(order(f"triple{j}.{letter}",3),group[side],strict=True):
                    compare(row,M,9000+4*j,(f,g,-f-g)[i])
            for j,group in enumerate(panel["sample"]):
                for i,row in zip(order(f"sample{j}.{letter}",48),group[side],strict=True):
                    k = j*48+i
                    freq = (1+int(hashword("new",k)[:4],16)%4096)/32
                    compare(row,M,9600+4*k,freq)
        M = matrix([(4*m,1) for m in panel["transfer_sites"]])
        for j,row in zip(order("other",48),panel["transfer"],strict=True):
            compare(row,M,14400+4*j,(1+int(hashword("transfer",j)[:4],16)%4096)/32)

    def test_brute_permutations(self):
        # An independent test of interval compatibility including ties.
        def fits(x,y,s):
            for p in permutations(y):
                if all(max(a,min(s*c,s*d))<=min(b,max(s*c,s*d))
                       for u,v in zip(x,p) for (a,b),(c,d) in zip(u,v)):
                    return True
            return False
        samples = [((j,j+1),(-j-1,-j)) for j in (-3,-2,0,2)]
        samples.append(((-1,1),SHELL))
        for a,b in product(product(samples,repeat=3),repeat=2):
            for s in (1,-1):
                self.assertEqual(matching(a,b,s),fits(a,b,s))
        self.assertEqual(verdict([((0,0),)],[((3,3),)]),2)

    def test_read_budget(self):
        panel,b = load("panel235.json"),load("blind235.json")
        design = load("bound235.json")["readers"]
        class Meter:
            def __init__(self,row):
                self.row,self.touched = row,set()
            def __getitem__(self,k):
                self.touched.update(range(k.start,k.stop))
                return self.row[k]
        for j,group in enumerate(panel["triple"]):
            for tag,weak in (("weak",True),("loud",False)):
                view = [[Meter(row) for row in table] for table in group]
                result,count = run_path(view,design,False,weak)
                self.assertEqual([result,count],b["results"]["clean"]["triple"][j][0][tag])
                self.assertEqual(sum(len(m.touched) for r in view for m in r),12+2*count)
                for r in view:
                    for m in r:
                        self.assertEqual(m.touched,set(range(len(m.touched))))

    def test_random_subsets(self):
        # Directly enumerate every subset on small lists. A subset can
        # choose only some midpoints, so feed paired rank sums directly.
        x = [-104,-86,-44,-41,-8,10,42,43,75,110]
        for p in product((-2,2),repeat=5):
            y = [v+w for v,w in zip(x,p+p)]
            for s in (-1,1):
                z = [s*v for v in y]
                a,b = balances(x),balances(z)
                rec = public_coin(x,z,2)
                for d,num,den in rec["counts"]:
                    hits = total = 0
                    for sel in combinations(range(5),d):
                        i = max(sel,key=a.__getitem__)
                        if a[i]>4:
                            v = sign(b[i])
                        else:
                            loud = max((b[h] for h in sel),key=abs)
                            v = -sign(loud) if abs(loud)>8 else 0
                        self.assertIn(v,(0,s))
                        hits += (v==s)
                        total += 1
                    self.assertEqual((hits,total),(num,den))

    def test_association_fault(self):
        # The only changed field is the association of the second
        # channel. Its multiset of within-pair contrasts is unchanged.
        p = load("panel235.json")
        for (a,b),(x,y) in zip(p["triple"],p["fault"],strict=True):
            self.assertEqual(a,x)
            self.assertEqual([r[:2] for r in b],[r[:2] for r in y])
            shape = lambda table: sorted(tuple(r[i]-r[i+1] for i in (2,4,6)) for r in table)
            self.assertEqual(shape(b),shape(y))

    def test_transfer(self):
        b,g = load("blind235.json"),load("grade235.json")
        t = g["transfer"]
        labels = [t["refs"][i] for i in order("other",48)]
        for result in b["results"].values():
            for family in ("triple","twins","fault"):
                for pair in result[family]:
                    for choice,rows in zip(pair,b["transfer"],strict=True):
                        for s in (choice["weak"][0],choice["loud"][0],*choice["bit"]):
                            for idx in (1,2):
                                for j in (0,1):
                                    votes = Counter(grade_sign(s*r[j][idx],*q[j])
                                                    for q,r in zip(labels,rows))
                                    key = "robust" if idx==2 else "clean"
                                    want = t["counts"][j][key] if s else {"silent":48}
                                    if family=="fault" and s:
                                        want = {("wrong" if k=="correct" else k):v for k,v in want.items()}
                                    self.assertEqual(votes,want)

    def test_waves(self):
        # The raw per-row estimates stay in the advertised intervals
        # even before intersection with the other prefixes.
        panel,g = load("panel235.json"),load("grade235.json")
        for side,reader in enumerate(load("bound235.json")["readers"]):
            rows = panel["picard"][side]
            for j,r in zip(order("picard."+("a","b")[side],12),rows):
                (lo,hi),(u,v) = g["wave"][j][:2]
                for stress in (False,True):
                    x,c = first(r,reader,stress)
                    self.assertLessEqual(max(x-lo,hi-x),c)
                    for k in (1,2,3):
                        a,b = extend(r,reader,stress,k,SHELL)
                        self.assertTrue(a<=u<=v<=b)


if __name__=="__main__":
    unittest.main()
