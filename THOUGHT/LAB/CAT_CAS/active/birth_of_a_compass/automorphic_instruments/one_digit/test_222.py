"""Test scope isolation, shared list pricing, strict cutoff boundaries and failure cases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh observer222.py choose --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations
import unittest

import band220
import band222
from cutoff222 import critical, envelope, width_at, W
from digitbase import check
from disclose222 import report
from observer222 import offer, train, TRAINED
from range220 import target, vertices
from shared222 import select, expand


class Routing(unittest.TestCase):
    def test_names(self):
        f = band222.path
        self.assertEqual(f("t218_rules.json"),"t218_rules.json")
        self.assertEqual(f("sparse.json"),"t222_sparse.json")
        for k in (208,218,220):
            self.assertEqual(f(f"t{k}_integrals.jsonl"),"t222_integrals.jsonl")
            with self.assertRaisesRegex(ValueError,"Wrong band"):
                f(f"t{k}_gauge.json")
        with self.assertRaisesRegex(ValueError,"Foreign output"):
            band222.finish("../x.json",{},False)
        with self.assertRaisesRegex(ValueError,"Use --check"):
            band222.finish("survey.json",{},True)

    def test_context(self):
        self.assertEqual(band220.LOW,220)
        with band222.route():
            self.assertEqual((band220.CEILING,band220.WIDTH,band220.COUNT),(224,254,865))
            self.assertEqual(band220.path("direct.json"),"t222_direct.json")
            band220.preflight(False)
        self.assertEqual(band220.path("direct.json"),"t220_direct.json")

    def test_input(self):
        x = check("t222_eleven.json")
        self.assertEqual(len(x["primes"]),11)
        self.assertTrue(all(len(t)==11 and all(type(v) is int for v in t) for t in x["packets"]))
        self.assertIn("TRANSFER222.md",x["sources"])


class Purchasing(unittest.TestCase):
    def choice(self,items):
        return select((0,[dict(proposal=t,p=i) for i,t in enumerate(items)]))

    def test_whole_before_entries(self):
        # Pair 2,3 covers two singletons. The other shared site 5
        # only covers partial entries across three different pairs.
        r = self.choice([[2],[3],[0,5],[1,5],[4,5]])
        self.assertEqual(r["proposal"],[2,3])
        self.assertEqual(len(r["scores"]),21)

    def test_multiplicity(self):
        self.assertEqual(self.choice([[1,6],[4,6],[3,4]])["proposal"],[4,6])

    def test_lexicographic(self):
        r = self.choice([[],[4],[4]])
        self.assertEqual(r["proposal"],[0,4])
        self.assertEqual(r["high"],[5,6])
        self.assertEqual(self.choice([[]])["proposal"],[0,1])

    def test_reject_bad_lists(self):
        for seq in ([0,1,2],[2,2],[4,2],[8]):
            with self.assertRaises(ValueError):
                self.choice([seq])
        with self.assertRaises(ValueError):
            expand([self.choice([[4]])],[dict(packet=1,p=0)])

    def test_real_orders(self):
        s = check("t222_shared.json")
        q = check("t222_radius.json")["orders"]
        self.assertEqual(s["orders"],expand(s["groups"],q))
        for g in s["groups"]:
            cuts = [t["proposal"] for t in q if t["packet"]==g["packet"]]
            def weight(pair):
                return sum(all(x in pair for x in z) for z in cuts),sum(x in pair for z in cuts for x in z)
            self.assertEqual(list(max(combinations(range(7),2),key=weight)),g["proposal"])
        for a in ("high","proposal"):
            self.assertEqual(s["costs"][a]["unique"],2*len(s["groups"]))
        self.assertEqual(s["levels"] if "levels" in s else check("t222_radius.json")["levels"],[2,4,8,16,32])

    def test_no_credit(self):
        arms = ("proposal","high")
        out = {a:dict(credit=False,mask=5,status="pass",correct=True,minimum=True) for a in arms}
        r = dict(packet=2,p=151,eligible=False,valid=True,match=True,out=out)
        stats = report([r],{a:dict(unique=2) for a in arms})
        self.assertIsNone(stats["strict"])
        self.assertEqual(stats["arms"]["proposal"]["complete"],[])


class Window(unittest.TestCase):
    def rows(self,*rows):
        return [tuple(map(Q,r)) for r in rows]

    def test_elimination(self):
        # Neither x nor x+y alone determines y. Together |y| <= 2e.
        m = self.rows((0,1,0),(0,1,1))
        edges = envelope(m)
        t,_ = critical(edges)
        self.assertEqual(t,W/4)
        lo,hi,*_ = target(m,t)
        self.assertEqual(hi-lo,W)
        self.assertTrue(offer(m,edges,0,t,t)["emit"])
        self.assertEqual(offer(m,edges,t,t,t)["reason"],"center")
        self.assertEqual(offer(m,edges,0,t/2,t)["reason"],"rival")
        self.assertEqual(offer(m,edges,0,2*t,2*t)["reason"],"width")

    def test_unseen_axis(self):
        m = self.rows((1,1,0),(0,0,0))
        edges = envelope(m)
        self.assertEqual(critical(edges),(None,None))
        self.assertEqual(width_at(edges,Q(1)),4)
        self.assertFalse(offer(m,edges,0,1,None)["emit"])

    def test_constant_rows_and_box(self):
        m = self.rows((-2,0,1),(0,0,0),(0,-1,0))
        edges = envelope(m)
        t,_ = critical(edges)
        self.assertEqual(t,W)
        for r in (Q(0),t/2,t,2*t,Q(4)):
            ys = [y for x,y in vertices(m,r)]
            self.assertEqual(max(ys)-min(ys),width_at(edges,r))
            self.assertEqual(max(ys)-min(ys)<=W,r<=t)

    def test_mixed_signs(self):
        for u in (-1,0,1):
            for v in (-3,0,3):
                m = self.rows((0,u,2),(0,v,-4),(0,1,-1),("1/100",1,0))
                edges = envelope(m)
                t,_ = critical(edges)
                for r in [Q(1,20),Q(1,5),Q(2)]:
                    l,h,*_ = target(m,r)
                    self.assertEqual(h-l,width_at(edges,r))
                    self.assertEqual(h-l<=W,r<=t)

    def test_archive(self):
        data = check("t222_archive.json")
        self.assertEqual(train(data["rows"]),(31,TRAINED))
        self.assertEqual(data["summary"]["joint"],91)
        self.assertEqual(data["summary"]["fixed"],9)


if __name__=="__main__":
    unittest.main()
