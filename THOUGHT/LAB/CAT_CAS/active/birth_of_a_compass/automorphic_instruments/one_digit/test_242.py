"""Cross-check the spatial instruments and independent alarm reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh test_242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements
"""
from functools import lru_cache
from itertools import combinations,product
from math import comb
from unittest import TestCase
import numpy as np

from bound235 import load
from forecast242 import SIZES,indices,distance,score,issue
from audit242 import triples,direct,describe
from grade242 import verdict
from forecast241 import C,B
from screen242 import near,packet_check,source
from inspect240 import columns
from sample242 import seeds


class SpatialTests(TestCase):
    def test_indices(self):
        for name,n,s in (("mixed",152,86),("new",66,0)):
            t = indices(name)
            count = comb(n,3)
            if s:
                count -= comb(s,3)+comb(n-s,3)
            self.assertEqual(len(t),count)
            self.assertEqual(SIZES[name],count)
            np.testing.assert_array_equal(t.T,triples(n,s))

    def test_projective_min(self):
        t = np.array([[0,1,2],[0,2,3],[1,2,3]])
        v = np.array([[2,3,1],[-1,5,8],[4,-7,-6],[9,12,-3]])
        distances = dict(distance(v))
        signed = score(distances["+"],t)
        collapsed = score(distances["|"],t)
        self.assertTrue(np.any(signed!=collapsed))
        self.assertTrue(np.all(collapsed<=signed))
        np.testing.assert_array_equal(signed,direct(v,t.T))
        values = []
        for s in product((-1,1),repeat=4):
            d = dict(distance(v*np.array(s)[:,None]))
            np.testing.assert_array_equal(d["|"],distances["|"])
            values.append(score(d["+"],t))
        np.testing.assert_array_equal(collapsed,np.min(values,axis=0))

    def test_score_on_line(self):
        for t in combinations(range(-3,4),3):
            x,y,z = t
            v = np.array(t)[:,None]
            value = score(dict(distance(v))["+"],np.array([[2,0,1]]))
            self.assertEqual(int(value[0]),max(y-x,z-y)**2)

    def test_all_ties_charged(self):
        x = np.array([4,0,1,0,0,9])
        a = issue(x)
        self.assertEqual(a["budget"]["1000"]["warn"],3)
        r = describe(x,{1,2},a)
        self.assertEqual(r["prices"]["1000"],[3,1,2,1])
        self.assertEqual(r["positive"]["1"],[0,1,3])
        self.assertEqual(r["all_cost"],4)
        broken = x.copy()
        broken[2] += 1
        with self.assertRaises(ValueError):
            describe(broken,{1,2},a)

    def test_verdict_separates_no_positives(self):
        def rule(total,hits):
            return dict(prices={"1000":[total,hits],"100":[total,hits]})
        arms = {"unit1+":rule(10,5),"unit1|":rule(10,5),"amp14+":rule(10,9),
                "amp14|":rule(20,9),"unit14+":rule(20,1)}
        self.assertIsNone(verdict(arms,0))
        self.assertEqual(verdict(arms,10),dict(shape=False,amplitude=True,gain_loss=True))
        arms["amp14|"] = rule(10,9)
        self.assertFalse(verdict(arms,10)["amplitude"])

    def test_held_out_packet_alignment(self):
        rows = load("sample242.json")["rows"]
        self.assertEqual([r["seed"] for r in rows],seeds())
        ref = load("companion242.json")["rows"]
        self.assertEqual([r["seed"] for r in ref],seeds()[-33:])
        for r in rows:
            for a in r["values"]["unit"]:
                self.assertLess(abs(np.linalg.norm(a)-100000),1.01)

    def test_all_survivors(self):
        for k,r in load("screen242.json")["results"].items():
            g = k.removesuffix("_stress")
            src,_ = source(g)
            data = columns(src,(7,),k!=g)
            edges = near(data)
            x = data[2]
            self.assertEqual(edges,{(i,j) for i,j in combinations(range(len(x)),2)
                if C*x[i][0]<=C*x[j][1]+2*B and C*x[j][0]<=C*x[i][1]+2*B})
            for i in r["selected"]:
                t = triples_cache(g)[i]
                self.assertEqual(packet_check(t,data),(i in r["buys"],i in r["actual"]))
            self.assertTrue(all(v>=0 for v in r["slack"]))


@lru_cache(maxsize=2)
def triples_cache(name):
    return indices(name)
