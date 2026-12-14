"""Check exact geometry, permutation invariance and independent prime factors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest test_236
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes
"""

from itertools import product
from math import pi,log
from random import Random
import unittest
import numpy as np

from bound235 import load
from budget229 import representatives
from common236 import feasible,scan
from confirm236 import hashword
from read236 import P,UNIT,observe,separation
from witness236 import vertices,rectangle


class Links(unittest.TestCase):
    def test_exact_strips(self):
        rng = Random(236)
        rect = ((-3,5),(-4,2))
        for j in range(1200):
            bands = tuple((rng.randrange(-6,7)*UNIT,*(v*UNIT for v in
                           sorted([rng.randrange(-7,8),rng.randrange(-7,8)]))) for _ in range(2))
            self.assertEqual(feasible(*rect,bands),bool(vertices(rect,bands)))
        self.assertTrue(feasible((0,1),(0,0),[(2,1,1)]))   # non-integral X = 1/2
        self.assertFalse(feasible((0,1),(0,0),[(2,1,1),(4,3,3)]))
        self.assertTrue(feasible((0,1),(0,0),[(2,1,1),(4,2,2)]))

    def test_overlap_characterization(self):
        # Brute force all possible sorted lists on a tiny closed grid.
        bags = list(product(((0,0),(0,1),(1,1),(1,2),(0,2)),repeat=3))
        def reports(b):
            return {tuple(sorted(z)) for z in product(*(range(l,h+1) for l,h in b))}
        support = list(map(reports,bags))
        for i,a in enumerate(bags):
            for j,b in enumerate(bags):
                self.assertEqual(separation(a,b)<=0,bool(support[i]&support[j]))

    def test_slope_collision(self):
        for a,b in product(range(1,14),repeat=2):
            bags = [sorted(x+y[i] for x,i in zip((-a,0,a),p)) for y in [(-b,0,b)] for p in P]
            dist = min(max(abs(x-y) for x,y in zip(v,u))
                       for i,u in enumerate(bags) for v in bags[:i])
            self.assertEqual(dist,min(a,b,2*abs(a-b)))

    def test_equivariance(self):
        data = load("panel236.json")
        readers = load("bound235.json")["readers"]
        opts = load("bound236.json")["options"]
        for i in (0,2,16,24,32):
            a,x,y,b = data["balanced"][i]
            for pressure in (False,True):
                orig = observe([a,x,y,b],readers,opts,pressure,False)
                truth = scan([a,x,y,b],readers,opts,pressure)[1]
                for p in P:
                    inp = [a[::-1],x,[y[j] for j in p],[col[1:]+col[:1] for col in b]]
                    now = observe(inp,readers,opts,pressure,False)
                    self.assertEqual(orig["order"],now["order"])
                    for u,v in zip(orig["probes"],now["probes"]):
                        self.assertEqual(u[0].bit_count(),v[0].bit_count())
                        self.assertEqual(u[1:],v[1:])
                    alt = scan(inp,readers,opts,pressure)[1]
                    self.assertEqual([x.bit_count() for s in truth for x in s],
                                     [x.bit_count() for s in alt for x in s])

    def test_geometry(self):
        r = load("repeat236.json")
        readers = load("bound235.json")["readers"]
        opts = load("bound236.json")["options"]
        for k in ("normal","faint"):
            for row,(ids,expected) in zip(r["fresh"][k],r["forecasts"][k]["clean"],strict=True):
                for sign,masks in zip((1,-1),expected,strict=True):
                    self.assertEqual(rectangle(row,readers,opts,ids,sign)[0],masks)

    def test_prime_product(self):
        r = load("repeat236.json")
        z = np.array([complex(a,b) for a,b in representatives(64)])
        w,ang = np.log(abs(z)),np.angle(z)
        R = 1/(64**4*(1-65.**-6))
        for j,d in enumerate(load("bound236.json")["options"]):
            n = 4*d["m"]
            M = np.exp(-1j*np.outer([-n,n],ang)-(6+1j*d["t"]/1000)*w)
            for k,p in (("normal",17000),("faint",17500)):
                for i,row in enumerate(r["fresh"][k]):
                    h = hashword(k+".frequency",i)
                    f = 4*pi*(1+int(h[:4],16)%128)/log(13)
                    g = 4*pi*(128 if k=="faint" else 1+int(h[4:8],16)%128)/log(5)
                    order = sorted(range(3),key=lambda l:hashword(k+str(i)+".z"+str(j),l))
                    for l,obs in zip(order,row[3][j],strict=True):
                        a = 2*np.cos((p+4*i)*ang+(f,g,-f-g)[l]*w)
                        v = -np.log(abs(1-a*M+M*M)).sum(axis=1)
                        self.assertLess(np.ptp(v-np.array(obs)/10**14),2*(3e-7+R))


if __name__=="__main__":
    unittest.main()
