"""Check tags, memory, endpoints and planar consistency independently.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest test_237
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
"""

import unittest
from itertools import product,combinations_with_replacement
from math import log,pi
import numpy as np
from rank237 import summary,pack,unpack,advance,ARMS,cover
from count237 import unpack_window,pack_window,size
from read236 import P
from read237 import reports,boxes
from rate237 import samples,frames,outer,meet
from bound235 import load
from tag237 import diagnose
from grade237 import ids,params
from budget229 import representatives
from witness236 import vertices
from fractions import Fraction as Q


class TestMemory(unittest.TestCase):
    def test_sorted(self):
        vals = list(product(range(3),repeat=3))
        def fits(a,b):
            return any(all(abs(a[j]-b[i])<=1 for i,j in enumerate(p)) for p in P)
        for a,b in product(vals,repeat=2):
            self.assertEqual(fits(a,b),all(abs(x-y)<=1 for x,y in zip(sorted(a),sorted(b))))
        for r,s in product(combinations_with_replacement(range(3),3),repeat=2):
            low,high = summary((r,s))
            for x in vals:
                self.assertEqual(fits(x,r) and fits(x,s),
                                 all(h-1<=z<=l+1 for h,l,z in zip(high,low,sorted(x))))

    def test_central(self):
        for n in range(1,5):
            for d in range(6):
                for i in range(size(d,n)):
                    z = unpack_window(i,d,n)
                    self.assertEqual(pack_window(z,d),i)

    def test_cover(self):
        rows = [[10,20,30] for j in range(6)]
        for k,r in enumerate(rows):
            r[k//2] += 1 if k%2 else -1
        self.assertEqual(len(cover(rows)[0]),6)
        self.assertEqual(len(cover(rows+rows)[0]),6)

    def test_invalid(self):
        ds = [load("bound236.json")["options"][j] for j in ARMS]
        e = ds[0]["cap"]
        state = 2*[((0,0,0),(0,0,0))]
        z = pack(ds,state)
        rows = [(2*e+1,)*3,(0,)*3]
        impossible = advance(ds,z,rows)
        self.assertIsNone(unpack(ds,impossible))
        self.assertEqual(advance(ds,impossible,rows),impossible)

    def test_all_windows(self):
        d = load("stream237.json")
        out = load("read237.json")
        ds = [load("bound236.json")["options"][j] for j in ARMS]
        for k,group in d["samples"].items():
            for row,call in zip(group,out["calls"][k],strict=True):
                stream = reports(ds,row[3])
                target = []
                for col in stream:
                    order = np.sort(np.array(col,dtype=np.int64),axis=1)
                    target.append(tuple(tuple(map(int,v)) for v in (order.min(axis=0),order.max(axis=0))))
                self.assertEqual(unpack(ds,call["code"]),tuple(target))
                # Compare to a fresh update using exact rank windows.
                more = [col[1] for col in stream]
                self.assertEqual(advance(ds,call["code"],more),call["code"])

    def test_three_rows_full_archive(self):
        # Recover direction from all 64 raw columns via independent polygon vertices.
        readers = load("bound235.json")["readers"]
        ds = [load("bound236.json")["options"][j] for j in ARMS]
        seen = load("read237.json")["calls"]
        for k,group in load("stream237.json")["samples"].items():
            for row,truth in zip(group,seen[k],strict=True):
                a,x,y = boxes(row,readers)
                def clipped(u,v):
                    return max(u[0],v[0]),min(u[1],v[1])
                for sign,mask in zip((1,-1),truth["traces"][-1],strict=True):
                    columns = []
                    for d,col in zip(ds,reports(ds,row[3]),strict=True):
                        sorted_rows = [sorted(sign*v for v in r) for r in col]
                        columns.append([(d["c"],(max(t)-d["cap"])*10**12,
                                         (min(t)+d["cap"])*10**12) for t in zip(*sorted_rows)])
                    def orient(b):
                        return tuple(sorted(sign*w for w in b))
                    answer = 0
                    for j,p in enumerate(P):
                        for h,q in enumerate(P):
                            r = [(clipped(a[w][0],orient(x[i])),clipped(a[w][1],orient(y[p[i]])))
                                 for i,w in enumerate(q)]
                            if any(l>u for b in r for l,u in b):
                                continue
                            if any(all(vertices(b,(columns[0][t[i]],columns[1][u[i]]))
                                       for i,b in enumerate(r)) for t,u in product(P,repeat=2)):
                                answer |= 1<<(j*6+h)
                    self.assertEqual(answer,mask)

    def test_permutation_diagnosis(self):
        a = [[(1,1),(0,0),(3,3)],[(0,0),(2,2),(6,6)],[(-1,-1),(-2,-2),(-5,-5)]]
        b = [(a[j][0],a[(j+1)%3][1],a[j][2]) for j in range(3)]
        self.assertEqual(diagnose(a,b),[0,1,0])
        # This time the third feature is constant across the rows.
        for z in (a,b):
            for j in range(3):
                z[j] = (*z[j][:2],(0,0))
        self.assertEqual(diagnose(a,b),[3,3,2])

    def test_tag_factors(self):
        # Independent finite Euler products for both zero-angle readings.
        obs = load("tag237.json")["calls"]
        z = np.array([complex(a,b) for a,b in representatives(64)])
        h = np.log(abs(z))
        M = np.exp(-np.outer(6+1j*np.array([0,2*pi/log(2)]),h))
        for k,group in obs.items():
            for i,(raw,signals) in enumerate(group):
                power,frequencies = params(k,i)
                for m,j in enumerate(ids(k,i)[1]):
                    w = 2*np.cos(power*np.angle(z)+float(frequencies[j])*h)
                    l,r = -np.log(abs(1-w*M+M*M)).sum(axis=1)
                    u,v = raw[0]
                    self.assertLess(abs((u[m]+v[m])/2e14-(l-r)),2*(3e-7+1/(64**4*(1-65**-6))))
                    self.assertEqual(u[m]-v[m],4*949000000)

    def test_geometry(self):
        # Enumerate all 6^3 projection assignments for this one forced match.
        entry = samples()[0]["normal"][12]
        ds = load("bound236.json")["options"]
        r = load("bound235.json")["readers"]
        for s in (1,-1):
            rect,obs,_ = frames(entry,ds,r,False,s)
            self.assertEqual(len(rect),1)
            shape, = rect.values()
            def ok(sub):
                return any(all(vertices(b,tuple(obs[j][p[i]] for j,p in zip(sub,ps)))
                           for i,b in enumerate(shape)) for ps in product(P,repeat=len(sub)))
            for sub in [(1,2),(2,6),(1,6)]:
                self.assertTrue(ok(sub))
            self.assertEqual(ok((1,2,6)),s==1)

    def test_gaps(self):
        for k,group in load("witness236.json")["cases"].items():
            x,y = [tuple(map(Q,b)) for b in group[0]["proof"][0]["spans"]]
            a,b = {"replay":(14,11),"normal":(11,10),"faint":(13,12)}[k]
            for j in range(1,17):
                self.assertEqual(meet(outer(x,j),outer(y,j)),j<a)
                self.assertEqual(meet(outer(x,j),y),j<b)
                self.assertEqual(meet(x,outer(y,j)),j<b)


if __name__=="__main__":
    unittest.main()
