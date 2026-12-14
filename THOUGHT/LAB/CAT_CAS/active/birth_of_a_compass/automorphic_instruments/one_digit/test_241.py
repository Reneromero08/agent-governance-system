"""Test the projection bounds, row witnesses, oracle refinement and conditional code.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates
"""

import unittest
from itertools import product,combinations
from random import Random

from bound235 import load
from forecast241 import A,B,L,P,DISTS,I,C,T,E,H,Y,cycles,span,cone,distances,parity,pool,triples
from adversary241 import check,impossible
from oracle241 import cells
from binding239 import xmap
from select240 import alphabet
from witness236 import vertices
from common236 import overlap
from read235 import box
from forecast240 import AX,AY


class TestPayment(unittest.TestCase):
    def test_combinatorics(self):
        self.assertEqual(sum(1 for _ in triples("new")),1540)
        self.assertEqual(sum(1 for _ in triples("mixed")),59136)
        seen = set()
        for p,q in combinations(range(6),2):
            if parity(p)!=parity(q):
                continue
            missing = tuple(next(j for j in I if j not in (P[p][i],P[q][i])) for i in I)
            self.assertIn(missing,P)
            self.assertNotIn(missing,seen)
            seen.add(missing)
            for u in range(6):
                self.assertEqual(alphabet(p,u),alphabet(q,u))
                self.assertNotEqual(P[xmap(p,u)][0],P[xmap(q,u)][0])
        self.assertEqual(seen,set(P))

    def test_metric(self):
        for p in P:
            d = distances(p)
            graph = [[0 if i==j else 99 for j in range(6)] for i in range(6)]
            for i,j in product(I,repeat=2):
                if p[i]!=j:
                    graph[i][j+3] = graph[j+3][i] = 1
            for k,i,j in product(range(6),repeat=3):
                graph[i][j] = min(graph[i][j],graph[i][k]+graph[k][j])
            self.assertEqual(graph,d)

    def test_cone(self):
        rng = Random(241)
        for _ in range(300):
            r = [sorted((rng.randrange(-4,5),rng.randrange(-4,5))) for i in range(6)]
            d = rng.choice(DISTS)
            w = rng.randrange(3)
            v = cone(r,d,w)
            # Relax the edge inequalities, without using distances on nonedges.
            z = [a for a,b in r]
            for t in range(6):
                for i,j in product(range(6),repeat=2):
                    if d[i][j]==1:
                        z[i] = max(z[i],z[j]-w)
            self.assertEqual(v,z if all(z[i]<=b for i,(a,b) in enumerate(r)) else None)

    def test_truth_window(self):
        # Exhaustive small-scale version. h,r may be unequal or zero.
        for h,r,a,b in product(range(4),range(4),range(13),range(13)):
            l = h+r
            vals = [0,a,a+b]
            q = [(x-e,x+e) for e in (h,r) for x in vals]
            self.assertEqual(any(cone(q,d,l) is not None for d in DISTS),
                    max(a,b)<=2*l and a+b<=2*(l+min(h,r)))

    def test_adversaries(self):
        d = load("adversary241.json")["results"]
        for name,info in load("forecast241.json")["groups"].items():
            r = pool(name)
            hits = set()
            for k,t in enumerate(triples(name)):
                block = [r[j] for j in t]
                if span(block)<=2*(A+L):
                    hits.add(k)
                    self.assertEqual(list(cycles(block)),info["details"][str(k)]["cycles"])
            self.assertEqual(hits,set(info["alarms"]["diameter"]))
            self.assertFalse(d[name]["open"])
            for k,w in d[name]["witnesses"].items():
                rows = [r[j] for j in info["details"][k]["triple"]]
                self.assertEqual(check(rows,w["missing"],w["reports"]),w)
                x,y,z,ax,ay = zip(*w["reports"])
                for p in w["perms"]:
                    for i,j in enumerate(P[p]):
                        u = overlap(box(x[i],H),box(ax[j],AX))
                        v = overlap(box(y[j],Y),box(ay[j],AY))
                        self.assertTrue(vertices((u,v),((C,T*(z[j]-E),T*(z[j]+E)),)))
            for k,w in d[name]["excluded"].items():
                rows = [r[j] for j in info["details"][k]["triple"]]
                for u,m,_ in info["details"][k]["cycles"]:
                    self.assertEqual(impossible(rows,m),w[str(u)+"."+str(m)])

    def test_closed_membership(self):
        rng = Random(658)
        for _ in range(200):
            q = [sorted((rng.randrange(-8,9),rng.randrange(-8,9))) for i in range(4)]
            (l,h),xs = q[0],q[1:]
            actual = cells((l,h),xs)
            ref = {tuple(i for i,(a,b) in enumerate(xs) if 2*a<=j<=2*b)
                   for j in range(2*l,2*h+1)}
            self.assertEqual(set(actual),ref-{()})
            for m,t in actual.items():
                self.assertEqual(m,tuple(i for i,(a,b) in enumerate(xs) if 2*a<=t<=2*b))

    def test_oracle_cost(self):
        for group,v in load("feedback241.json")["results"].items():
            for idx,f in v["details"].items():
                cells_seen = load("oracle241.json")["results"][group][idx]["possible"]
                for a in f["replies"]:
                    labels = dict(a["targets"])
                    self.assertEqual(len(labels),len(set(labels.values())))
                    self.assertTrue(any([b,u]==a["message"] and set(links)==set(labels)
                                    for b,u,links,_ in cells_seen))
                self.assertEqual(f["worst"],3 if int(idx) in (4000,5574) else 2)


if __name__=="__main__":
    unittest.main()
