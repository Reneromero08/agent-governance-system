"""Independent checks on sensing, transfer, blind coordinates and the double covers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_blind
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 blind reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import ast
from fractions import Fraction as F
from itertools import combinations, permutations
from pathlib import Path
from random import Random
import unittest

import blind
from blind import graph, recognize, select, student
from census import census, free_edges, reference
from evaluate import cuts, run_pair
from teaching import credit, expected, pack, unpack
from world import World, base_edges, fold, gate, navigation, paired, walk


class MeasurementTests(unittest.TestCase):
    def test_signed_family(self):
        for order in permutations(range(4)):
            for flips in range(16):
                def action(x):
                    return sum(((x >> j)&1) << i for i,j in enumerate(order)) ^ flips
                for x in range(16):
                    self.assertEqual(action(x^15), action(x)^15)
                    self.assertEqual(paired(action(x^15),4), paired(action(x),4))

    def test_one_bit(self):
        for d in (3,4,5):
            for x in range(1 << d):
                self.assertEqual(gate(gate(x)),x)
                y = paired(x,d)
                bit = paired(gate(x),d)[0]
                self.assertEqual(x, bit+sum((bit^b) << (i+1) for i,b in enumerate(y[:d-1])))

    def test_tape(self):
        for d in (3,4,5):
            w = World(d,1234+d)
            baseline = w.before(w.states,"check")
            self.assertEqual(len(set(baseline)), 1 << (d-1))
            for i,(kind,op) in enumerate(w.options):
                self.assertEqual(set(op), set(w.states))
                after = w.after(w.states,i,"check")
                self.assertEqual(after,tuple(baseline[op[x]] for x in w.states))
                split = len(set(zip(baseline,after)))
                self.assertEqual(split,{"legacy":2,"partial":3,"G":4}[kind]*(1 << (d-2)))
            audit = w.tape.receipt()
            self.assertGreater(audit["phase_trials"],0)
            self.assertEqual(audit["pre"],audit["post"])

    def test_square(self):
        path = (0,1,0,1)
        a,b = [walk(0,path,4,s) for s in (set(),{(0,1)})]
        self.assertEqual(a,[0,1,3,2,0])
        self.assertEqual(b,[0,14,12,13,15])
        self.assertEqual([paired(x,4) for x in a],[paired(x,4) for x in b])
        self.assertNotEqual(paired(gate(a[-1]),4),paired(gate(b[-1]),4))


class BlindTests(unittest.TestCase):
    def test_no_environment_import(self):
        tree = ast.parse(Path(blind.__file__).read_text(encoding="ascii"))
        self.assertFalse(any(isinstance(n,ast.Import) for n in ast.walk(tree)))
        self.assertEqual({n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)},
                         {"collections","itertools"})

    def test_anonymous_recoding(self):
        for d in (2,3,4,5,6):
            g = navigation(d,set())
            ids = Random(20+d).sample(range(100000),len(g))
            recoded = {ids[u]:{ids[v] for v in g[u]} for u in g}
            target = cuts([tuple((x>>i)&1 for i in range(d)) for x in g])
            for method in "AB":
                recovered = recognize(recoded,method)
                self.assertEqual(cuts([recovered[ids[x]] for x in g]), target)

    def test_bad_graphs(self):
        for method in "AB":
            for g in (graph((0,1,2,0)),graph((2,3,4,5,6)),graph((0,0)),
                      {0:{1},1:{0},2:{3},3:{2}}):
                self.assertIsNone(recognize(g,method))

    def test_every_single_switch(self):
        origins = navigation(4,set())
        self.assertEqual(len(base_edges(4)),16)
        for switch in base_edges(4):
            g = navigation(4,{switch})
            self.assertFalse(reference(g))
            self.assertEqual(sum(map(len,g.values())),64)
            for x in g:
                self.assertEqual({fold(y,4) for y in g[x]}, {fold(y,4) for y in origins[x]})
                self.assertTrue(all(x in g[y] for y in g[x]))

    def test_complete_census(self):
        report = census()
        self.assertEqual((report["cubes"],report["other"],report["disconnected"]), (6,505,1))
        self.assertEqual(report["disagreements"],0)
        # Every Q4 pair with a common neighbor has exactly two. Test this
        # independent necessary condition on the whole population.
        axes = free_edges()
        candidates = []
        for mask in range(512):
            g = navigation(4,{e for i,e in enumerate(axes) if mask & (1 << i)})
            if all(len(g[x]&g[y]) in (0,2) for x,y in combinations(g,2)):
                candidates.append(mask)
        self.assertEqual(candidates,report["cube_masks"])


class TransferTests(unittest.TestCase):
    def test_messages_and_ties(self):
        pairs = ((0,63),(1,42))
        self.assertEqual(unpack(pack(pairs)),(0,63,1,42))
        self.assertEqual(credit(student([(1,2,1,2),(1,1,1,2),(3,1,3,1)]),0),F(1,2))
        self.assertEqual(select((1,1),[(2,3),(3,4)],"A")[:2],(0,2))

    def test_control_by_brute_force(self):
        # Check the weighted mask optimization against all admissible messages.
        base = (0,0,0,1,1,2,2,2,2)
        rng = Random(4545)
        columns = [rng.choices(range(4),k=len(base)) for _ in range(8)]
        scores, limited = [], []
        for p,q in combinations([(i,j) for i,j in combinations(range(len(base)),2)
                                 if base[i] == base[j]],2):
            if base[p[0]] == base[q[0]]:
                continue
            s = credit(student([[col[i] for i in p+q] for col in columns]),3)
            scores.append(s)
            if {base[p[0]],base[q[0]]} == {0,2}:
                limited.append(s)
        self.assertEqual(expected(base,columns,3,{0,2}),
                         (sum(scores)/len(scores),sum(limited)/len(limited)))

    def test_full_trial(self):
        r = run_pair(4,0)
        self.assertTrue(r["agreement"])
        self.assertEqual(r["transfer"]["calls"],96)
        self.assertEqual(r["transfer"]["score"],1)
        for method in "AB":
            self.assertTrue(r["cube"][method]["steps"]["2048"]["exact"])
            self.assertTrue(r["twin"][method]["steps"]["2048"]["rejected"])


if __name__ == "__main__":
    unittest.main()
