"""Independent checks of the new predicates, prices and additional symmetries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_245
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize shared measurements to schedule a zero-error rank code
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from itertools import combinations,permutations,product
from math import comb
import unittest

from audit245 import AUDIT
from bound235 import load
from codes245 import mask,parity,book,public_price
from forecast245 import OUT,compiled,summary
from grade245 import GRADE
from reader244 import fit
from reader245 import predict,run
from train245 import FILE,P,C,BUDGET,features,oracle,public
from screen242 import source
from inspect240 import columns
from gas243 import packed,ranked


def closure(gens):
    elements = {P[0]}
    while True:
        more = {tuple(g[i] for i in h) for g in gens for h in elements}-elements
        if not more:
            return elements
        elements.update(more)


def simple(x):
    i,j,k,l = sorted(x)
    near = lambda v:v*C<=2*sum(BUDGET)
    if near(l-i):
        return 4
    if near(k-i) or near(l-j):
        return 2
    return int(near(j-i) and near(l-k))


class Study245(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = load(FILE)
        cls.public_plan = load(OUT)
        cls.audit = load(AUDIT)
        cls.grade = load(GRADE)
        cls.models = [cls.fit["fit"][k] for k in ("active","passive")]
        cls.edges = cls.fit["edges"]
        cls.maps = [public_price(m,cls.edges) for m in cls.models]
        cls.gas,_ = source("mixed")

    def test_no_trigger_no_queries(self):
        def fail(row):
            self.fail("Unnecessary expansion")
        self.assertEqual(run([([1,2,3],5),([1,3,4],5)],3,[1],fail),
                         dict(constant=5,varying=0,queries=0))

    def test_projection_coverage(self):
        self.assertEqual(self.fit["train_rows"],86)
        self.assertEqual(self.fit["fit"]["varying"],len(self.edges))
        self.assertEqual(self.edges,[[i,j] for i,j in combinations(range(24),2)
                                     if parity(P[i])==parity(P[j])])
        self.assertEqual(len(self.edges),132)
        self.assertEqual(self.public_plan["certificate"][0],dict(ok=True,verified=132))
        self.assertNotEqual(self.fit["fit"]["layout"],self.audit["renamed"]["layout"])

    def test_no_three_bit_price_and_equality(self):
        patterns = {}
        for gaps in product(range(1,10),repeat=3):
            a,b,c = gaps
            x = [0,a,a+b,a+b+c,1,2,0]
            tag = mask(self.models[0],x)
            patterns[tag] = book(self.maps[0][tag])["bits"]
            self.assertEqual(predict(self.models[0],x),oracle(x,self.edges))
            # Check a middle rank suffices whenever the extremes are apart.
            if sum(gaps)>6:
                for i,j in self.maps[0][tag]:
                    self.assertTrue(P[i][1]!=P[j][1] and P[i][2]!=P[j][2])
            else:
                self.assertEqual(len(self.maps[0][tag]),132)
        self.assertEqual(set(patterns.values()),{0,1,2,4})
        self.assertEqual(patterns,{int(k):v for k,v in self.audit["price"]["patterns"].items()})

    def test_prices_from_independent_classes(self):
        for k,r in self.public_plan["books"].items():
            edges = self.maps[0][int(k)]
            self.assertTrue(all(r["code"][u]!=r["code"][v] for u,v in edges))
            self.assertEqual(len(set(r["code"])),r["symbols"])
            for bit in (0,1):
                side = [j for j,v in enumerate(P) if parity(v)==bit]
                # Enumerate every subset, independently of the coloring algorithm.
                peak = max(m.bit_count() for m in range(1<<len(side))
                           if all(not (m>>i&1 and m>>j&1) for i,j in
                                  combinations(range(len(side)),2) if (side[i],side[j]) in edges))
                self.assertEqual((len(side)+peak-1)//peak,r["symbols"])

    def test_compiler_matches_exhaustive_subsets(self):
        data = columns(self.gas,(7,),False)
        values = sorted(public(data))
        for x in (values[::10],values[85:101],values[114:131]):
            counts = compiled(x,self.models)
            self.assertEqual(sum(counts.values()),comb(len(x),4))
            for t in combinations(range(len(x)),4):
                r = features(x,t)
                i,j = (mask(m,r) for m in self.models)
                self.assertEqual(book(self.maps[0][i])["bits"],simple(x[k] for k in t))
                counts[i,j] -= 1
            self.assertFalse(+counts)

    def test_all_censuses(self):
        for tag in ("nominal","stress"):
            plans = self.public_plan["results"][tag]["panels"]
            grade = self.grade["results"][tag]
            self.assertEqual(plans["all"]["total"],comb(152,4))
            self.assertEqual(plans["late"]["total"],comb(66,4))
            self.assertEqual(plans["all"]["active_nonzero"],grade["checked"])
            self.assertEqual([plans["all"]["widths"][str(i)] for i in (0,1,2,4)],
                             [21346949,14397,12682,22])
            self.assertEqual(plans["all"]["public_bits"],39849)
            self.assertEqual(plans["late"]["public_bits"],736)
            self.assertEqual(plans["late"]["passive_errors"]["unsafe_contexts"],118)
            for p,r in plans.items():
                real = grade["panels"][p]
                self.assertLessEqual(real["hindsight_bits"],r["public_bits"])
                self.assertEqual(real["grades"]["active"]["possible"]["total"],0)
                self.assertEqual(real["grades"]["passive"]["possible"]["total"],0)
            self.assertEqual(grade["panels"]["historical"]["grades"]["online244"]["actual"]["total"],602)
            self.assertEqual(grade["panels"]["all"]["hindsight_nonzero"]["3"],4)

    def test_twins_and_missing_witness(self):
        data = columns(self.gas,(7,),False)
        x = public(data)
        a,b = self.audit["twins"]
        self.assertEqual(len({i//2 for i in a["rows"]+b["rows"]}),8)
        for r in (a,b):
            t = r["rows"]
            y,z = ranked((0,0),t,packed(data,t)[1])
            self.assertEqual([P[z][i] for i in P[y]],a["x_pilot"])
            self.assertEqual(list(P[z]),a["y_pilot"])
            self.assertEqual(simple(x[i] for i in t),r["bits"])
        self.assertEqual([a["bits"],b["bits"]],[0,4])
        e = self.audit["exposed"]
        self.assertGreaterEqual(min(e["rows"]),86)
        for w in e["words"]:
            self.assertTrue(all(abs(C*v-e["common"][j])<=sum(BUDGET) for v,j in zip(e["x"],w)))
        self.assertNotEqual(e["words"][0],e["words"][1])
        self.assertEqual(len({parity(w) for w in e["words"]}),1)
        self.assertEqual([book(m[i])["bits"] for m,i in zip(self.maps,e["patterns"])],[1,0])

    def test_five_essential_at_most_four_on_a_path(self):
        q = self.audit["price"]
        self.assertEqual(len(q["critical"]),5)
        for case in q["critical"]:
            a,b = case["patterns"]
            self.assertEqual((a^b).bit_count(),1)
            self.assertNotEqual(*case["widths"])
        for k,expected in q["patterns"].items():
            node = q["tree"]
            while isinstance(node,list):
                i,j = node[0]
                atom = next(p for p,f in enumerate(self.models[0]["atoms"]) if f[i]==1 and f[j]==-1)
                node = node[1+((int(k)>>atom)&1)]
            self.assertEqual(expected,node)
        self.assertEqual(q["worst"],4)

    def test_peer_transposition_limit(self):
        for info in self.audit["peer"]:
            motions = set(map(tuple,info["motions"]))
            tasks = [(a,b) for a,b in combinations(P,2) if tuple(b.index(k) for k in a) in motions]
            solution = fit(4,tasks)
            self.assertEqual((len(tasks),len(solution["reads"]),solution["bits"]),(24,4,1))
            key = {p:(parity(p),c) for p,c in zip(P,solution["code"])}
            def ok(s):
                def move(p):
                    return key[tuple(p[i] for i in s)]
                return all((key[a]==key[b])==(move(a)==move(b)) for a,b in combinations(P,2))
            group = set(filter(ok,P))
            swaps = {p for p in group if sum(i!=j for i,j in enumerate(p))==2}
            self.assertEqual((len(swaps),len(closure(swaps)),len(group)),(2,4,8))
            self.assertTrue(any(closure(swaps|{p})==group for p in motions))
            self.assertEqual(info["groups"]["compiled"]["exact"],8)
            self.assertEqual(info["missed"],0)


if __name__=="__main__":
    unittest.main()
