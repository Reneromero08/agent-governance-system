"""Test source reconstruction, permutation labels, conflict graphs and the two limits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

import unittest
from itertools import combinations,product
from random import Random

from binding239 import alternatives,parity,xmap
from bound235 import load
from certificate239 import FOUR,edges,lean_tables
from graph239 import report
from pairs239 import raw,mixed,pair_test,predict
from peel227 import HERE
from read239 import P,rivals
from review239 import exposure
from scan239 import Scan,HEIGHTS
from picard230 import Bessel,Odd
from wave239 import triples
import numpy as np


class TestTransfer(unittest.TestCase):
    def test_locator_kernel(self):
        scan = Scan(10,24)
        for r in (25.12,31.23,36.71):
            a = Odd(10,Bessel(r),None).constraints(24,HEIGHTS)
            self.assertLess(np.max(abs(a-scan.matrix(r))),2e-10)

    def test_composition(self):
        for i,j in product(range(6),repeat=2):
            a = xmap(i,j)
            self.assertEqual(parity(i),parity(a)^parity(j))
            self.assertEqual(tuple(P[j].index(q) for q in P[a]),P[i])
            if i!=j:
                self.assertEqual(parity(i)==parity(j),all(u!=v for u,v in zip(P[i],P[j])))

    def test_clique_and_chromatic(self):
        rng = Random(239)
        for n in range(1,7):
            for _ in range(10):
                E = {e for e in combinations(range(n),2) if rng.random()<.5}
                d = report(E,n)
                size = max(j for j in range(1,n+1) if any(
                    all(e in E for e in combinations(S,2)) for S in combinations(range(n),j)))
                chi = next(c for c in range(1,n+1) if any(
                    all(v[i]!=v[j] for i,j in E) for v in product(range(c),repeat=n)))
                self.assertEqual((size,chi),(len(d["clique"]),d["chi"]))
                self.assertIsNone(report(E|{(0,0)},n)["chi"])

    def test_online_new_edge(self):
        online = {0:0,1:0}
        d = report({(0,1)},2,online)
        self.assertEqual([0,0],d["online"])
        self.assertEqual(1,d["online_bad"])
        self.assertEqual(2,d["chi"])

    def test_true_tags_and_repair(self):
        runs = [r for g in ("low","high") for rows in load(g+"_read239.json")["cases"].values()
                for r in rows if len(r["links"])>1]
        runs.extend(r for d in load("mix239.json")["detail"].values() for r in d.values())
        for r in runs:
            k = r["target"]
            self.assertIn(tuple(r["sent"]),alternatives(r)[k])
            table = {}
            for i,z in r["links"]:
                for u,v in z:
                    # Directly label rounded-column permutations, bypassing xmap.
                    x = P.index(tuple(P[u][j] for j in P[i]))
                    tag = FOUR[x],u
                    self.assertEqual(table.setdefault(tag,i),i)
            self.assertTrue(all(FOUR[i]!=FOUR[j] for i,j in edges(r)))

    def test_mixed_alarm(self):
        for k in ("nominal","stress"):
            h = load("mix239.json")["results"][k]
            self.assertEqual(predict(pair_test(raw(),k=="stress"),mixed()),h["observed"])
            self.assertEqual(h["totals"]["scores"]["split"]["failures"],[2603,2830])

    def test_loops(self):
        rows = load("mix239.json")["detail"]["nominal"]
        e = {p for r in rows.values() for p in rivals(alternatives(r))}
        self.assertEqual(666,len(e))
        self.assertEqual(36,sum(u==v for u,v in e))
        for g,a in (("low",7),("high",6)):
            d = load("graph239.json")["results"]["nominal"]["local"][g]
            self.assertEqual(a,d["first"][0])

    def test_lean_inputs(self):
        self.assertIn(lean_tables(),(HERE/"PacketRanks.lean").read_text())
        self.assertEqual(list(triples())[74],(0,7,13))
        self.assertEqual(mixed()[2603],(8,20,26))
        self.assertEqual(mixed()[2830],(9,21,27))

    def test_selection_replay(self):
        self.assertEqual([(d["case"],d["clean"]["probe"],d["reply"]["probe"],
                           d["reply"]["pruned"]) for d in exposure()],
                         [(12,6,1,False),(17,6,3,False)])


if __name__=="__main__":
    unittest.main()
