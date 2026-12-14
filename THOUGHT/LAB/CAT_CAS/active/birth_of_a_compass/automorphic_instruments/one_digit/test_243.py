"""Controls for four-packet learning, component joins and anonymous decoding.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_243 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover disconnected ambiguity in anonymous four-row records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: calibrate a recorder on archived waves, holding all quartet outcomes back
"""
from collections import Counter
from functools import cache
from itertools import combinations, product
from random import Random
import unittest

from blind_atoms242 import complete, systems
from bound235 import load
from forecast243 import hop, templates, route
from gas243 import census, hall, observe, packed, ranked, I, P
from hop242 import wave_tape
from inspect240 import columns
from join243 import action, coupled
from reader243 import exchanges, fit, laws, relation_table
from screen242 import source
from train243 import hide, lesson, message, LINKS, MODEL
from witness243 import assemble


class Recorder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet = load(MODEL)
        cls.model = cls.packet["model"]
        cls.worlds = complete(cls.model["sources"])
        cls.actions = exchanges(cls.worlds)
        cls.table,cls.reps,cls.sizes = relation_table(list(cls.actions.values()))

    def test_unresolved(self):
        bags = self.packet["bags"]
        self.assertEqual(len(systems(bags)),1)
        self.assertGreater(len(systems(bags[:1])),1)
        with self.assertRaisesRegex(ValueError,"incidence"):
            fit(bags[:1],lambda a,b:self.fail("Asked too early"))

    def test_orbits_and_laws(self):
        self.assertEqual((len(self.worlds),len(self.actions),len(self.reps)),(576,18,42))
        self.assertEqual(sum(self.sizes),165600)
        self.assertEqual(Counter(self.model["classes"]).most_common()[-1][1],12)
        self.assertEqual(sorted(Counter(self.model["classes"]).values()),[12]*48)
        rules = laws(self.table)
        self.assertEqual(len(rules),23)
        for rule in rules:
            # Rows in the same class must have exactly the same neighborhood.
            signatures = [sum(1<<j for j,b in enumerate(row) if i==j or b&rule)
                          for i,row in enumerate(self.table)]
            self.assertTrue(all((signatures[i]==signatures[j])==bool(b&rule)
                                for i,row in enumerate(self.table) for j,b in enumerate(row) if j<i))

    def test_costs_by_remaining_hypotheses(self):
        rules = frozenset(laws(self.table))
        bits = {1<<i for i in range(len(self.reps))}
        @cache
        def tree(pool,depth):
            if len(pool)<2:
                return True
            if len(pool)>2**depth:
                return False
            for b in bits:
                yes = frozenset(r for r in pool if b&r)
                if yes and yes!=pool and tree(yes,depth-1) and tree(pool-yes,depth-1):
                    return True
            return False
        self.assertFalse(tree(rules,5))
        self.assertTrue(tree(rules,6))
        target = sum(1<<i for i in self.model["selected"])
        others = rules-{target}
        def isolates(columns):
            return all((target^r)&sum(columns) for r in others)
        self.assertFalse(any(isolates(pair) for pair in combinations(bits,2)))
        self.assertTrue(any(isolates(triple) for triple in combinations(bits,3)))

    def test_renamed_rank_positions(self):
        for i in range(3):
            key = "Study243/test/"+str(i)
            model = lesson(key)["model"]
            inferred = dict(zip(complete(model["sources"]),model["classes"],strict=True))
            codes = {(inferred[hide(w,key)],message(w)) for w in LINKS}
            self.assertEqual([len(codes),len({x for x,y in codes}),len({y for x,y in codes})],
                             [48,48,48])

    def test_position_sensitive_negative_control(self):
        # A recorder that also sends the destination of the first x slot
        # breaks the assumption of exchangeability. Find a contradiction.
        truth = {hide(w):(message(w),P[w[0]][0]) for w in LINKS}
        cells = [truth[w] for w in self.worlds]
        pairs = [(i,j) for i,j in combinations(range(len(cells)),2) if cells[i]==cells[j]]
        self.assertTrue(any(cells[a[i]]!=cells[a[j]] for a in self.actions.values() for i,j in pairs))


class Geometry(unittest.TestCase):
    def test_small_exact_windows(self):
        rng = Random(243)
        for xs in ([0,1,2,100],[0,2,100,102],[0,1,2,2],[0,3,6,9],
                   [rng.randrange(-7,8) for _ in range(15)]):
            split = 3
            forms = [((1,0),(3,2)),((2,2),(2,2))]
            got,_ = hop(sorted((v,i) for i,v in enumerate(xs)),forms,split)
            want = {}
            for t in combinations(range(len(xs)),4):
                a,b,c,d = sorted(xs[i] for i in t)
                mark = int(min(c-a,d-b)<=2)+2*int(max(b-a,d-c)<=2)
                if mark and max(t)>=split:
                    want[t] = mark
            self.assertEqual(got,want)

    def test_walk_restores_every_word(self):
        _,tape = wave_tape()
        before = bytes(tape.words)
        forms,_ = templates(load(MODEL)["model"],False)
        found,_,blocks,_,_ = route(tape,forms)
        self.assertEqual(before,bytes(tape.words))
        self.assertEqual(len(found),98427)
        self.assertEqual(found[(24,46,88,92)],2)
        self.assertEqual(sorted(sum(blocks,[])),list(range(76)))

    def test_all_marriage_masks(self):
        for choices in product(range(16),repeat=4):
            brute = any(all(choices[i]&(1<<p[i]) for i in I) for p in P)
            self.assertEqual(bool(hall(*choices)),brute)

    def test_census_against_direct_subsets(self):
        rng = Random(77)
        n = 16
        edges = {e for e in combinations(range(n),2) if rng.randrange(3)==0}
        got,counts = census(n,10,edges)
        expected = []
        for t in combinations(range(n),4):
            if t[-1]<10:
                continue
            graph = set(combinations(t,2))&edges
            if (any(set(combinations(g,2))<=graph for g in combinations(t,3)) or
                any(set(a).isdisjoint(b) for a,b in combinations(graph,2))):
                expected.append(t)
        self.assertEqual(got,expected)
        self.assertEqual(sum(counts),1820-210)

    def test_true_and_foreign_packets(self):
        labels,cycles = action()
        self.assertEqual(Counter(cycles.values()),{1:4,2:3})
        rows,_ = source("mixed")
        data = columns(rows,(7,),False)
        local,_,_ = assemble(data)
        for t,bit,actual,naive in [((24,46,88,92),2,True,True),
                                   ((2,14,38,130),1,False,False),
                                   ((4,51,121,136),2,False,False)]:
            _,pairs = observe(data,t,labels)
            readings,orders = packed(data,t)
            answers = coupled(readings,labels,cycles)
            self.assertTrue(pairs)
            self.assertEqual({m for m,c in answers},{bit})
            sender = labels[ranked((0,0),t,orders)]
            self.assertEqual((bit,sender) in answers,actual)
            self.assertEqual(t in local["possible"],naive)


if __name__=="__main__":
    unittest.main()
