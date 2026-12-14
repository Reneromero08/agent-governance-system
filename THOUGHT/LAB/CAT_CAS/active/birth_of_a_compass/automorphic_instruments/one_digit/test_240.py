"""Check the geometry, closed intervals, codebooks and explicit lower witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q
from itertools import combinations, permutations, product
import unittest

from bound235 import load
from cost240 import hexagon, bottleneck
from digitbase import HERE
from forecast240 import ARMS, AX, AY, H, T, Y, design, slopes, references, measures, caps
from match240 import messages
from read239 import P
from witness240 import definitions, generate


class TestLinkWindow(unittest.TestCase):
    def test_best_slopes(self):
        result = load("forecast240.json")
        self.assertEqual(result["widths"],[AX,AY,H,Y])
        ranking = []
        for pair in combinations(range(8),2):
            r,s = design(pair)
            # Solve strip feasibility by intersecting vertical intervals at x = R.
            lines = slopes(pair)
            lo = max(-b-Q(c,T)*r for c,b in lines)
            hi = min(b-Q(c,T)*r for c,b in lines)
            self.assertEqual(lo,hi)
            self.assertEqual(lo,s*r)
            ranking.append((r,list(pair)))
        self.assertEqual(sorted(ranking),[(Q(x),p) for x,p in result["ranking"]])
        self.assertEqual([6,7],min(ranking)[1])
        self.assertEqual(7,min(range(8),key=lambda i:design((i,))[0]))

    def test_corners_and_exchange(self):
        refs = references(load("companion240.json")["rows"])
        for key in ("single","wide"):
            menu = ARMS[key]
            data = load("forecast240.json")["arms"][key]
            D = Q(data["diameter"])
            self.assertEqual(D,2*(H+design(menu)[0]))
            pairs = []
            for i,j in combinations(range(32),2):
                dist = [abs(a-b) for a,b in product(refs[i][0],refs[j][0])]
                if max(dist)<=D:
                    pairs.append([i,j])
                else:
                    self.assertGreater(min(dist),D)
            self.assertEqual(pairs,data["pairs"])
            self.assertEqual(pairs,[[r["index"] for r in rows] for rows in data["witnesses"]])
            self.assertEqual(len(set(sum(pairs,[]))),16)
            for rows in data["witnesses"]:
                for a,b in (rows,rows[::-1]):
                    q = list(map(Q,a["alternative"]))
                    self.assertTrue(all(abs(v)<=4*T for v in q))
                    other = [Q(b["alternative"][0]),*measures(q,menu)[1:]]
                    for obs in [other,*(measures(p,menu) for p in product(*refs[a["index"]]))]:
                        for u,v,e in zip(obs,a["observed"],caps(menu),strict=True):
                            self.assertLessEqual(abs(u-v),e)
                    self.assertTrue(all(u!=v for u,v in zip(a["observed"],b["observed"],strict=True)))

    def test_convex_matchings(self):
        # Every row-convex four-by-four support containing the identity.
        rows = [[range(a,b+1) for a in range(i+1) for b in range(i,4)] for i in range(4)]
        other = list(permutations(range(4)))[1:]
        for m in product(*rows):
            alt = any(all(p[i] in m[i] for i in range(4)) for p in other)
            exchange = any(i in m[j] and j in m[i] for i,j in combinations(range(4),2))
            self.assertEqual(alt,exchange)
        cycle = [{0,1},{1,2},{0,2}]
        self.assertFalse(any(i in cycle[j] and j in cycle[i] for i,j in combinations(range(3),2)))
        self.assertTrue(all((i+1)%3 in cycle[i] for i in range(3)))

    def test_hexagon(self):
        for j in range(-60,121):
            c = Q(j,37)
            eps = Q(hexagon(c)[1])
            # With slope one already present the closest possible swap has radius 1/2.
            self.assertEqual(min(max(bottleneck(v,s,False) for v in (Q(1),c))
                                for s in ((2,1,0),(0,2,1),(1,0,2))),Q(1,2))
            self.assertEqual(eps< Q(1,2),abs(c)<Q(1,2) or abs(c-1)<Q(1,2))
        self.assertEqual(hexagon(Q(6,5))[1:3],["1/5","6/5"])

    def test_anchor(self):
        for u in range(6):
            for i,j in combinations(range(6),2):
                a,b = [messages(k,(u,)) for k in (i,j)]
                self.assertEqual(a["anchor"]==b["anchor"],P[i][0]==P[j][0])
                cycle = all(x!=y for x,y in zip(P[i],P[j],strict=True))
                self.assertEqual(a["split"]==b["split"],cycle)
                self.assertNotEqual((a["split"],a["anchor"]),(b["split"],b["anchor"]))

    def test_pairs_of_messages(self):
        records = load("match240.json")["records"]
        records.update({"mix_"+k:d for k,d in load("extend240.json")["records"].items()})
        for key,d in records.items():
            for r in d["ambiguous"].values():
                words = {}
                for p,seqs in r["links"]:
                    for seq in seqs:
                        for name,msg in messages(p,tuple(seq)).items():
                            words.setdefault(name,{}).setdefault(msg,set()).add(p)
                sent = messages(r["p"],tuple(r["sent"]))
                for name,table in words.items():
                    self.assertIn(r["p"],table[sent[name]])
                    self.assertEqual(name in r["failures"],any(len(v)>1 for v in table.values()),key)
                    self.assertEqual(name in r["misses"],len(table[sent[name]])>1,key)

    def test_literals(self):
        s = definitions(generate())
        self.assertEqual(s,definitions(load("witness240.json")["cases"]))
        self.assertIn(s,(HERE/"BothSides.lean").read_text())


if __name__=="__main__":
    unittest.main()
