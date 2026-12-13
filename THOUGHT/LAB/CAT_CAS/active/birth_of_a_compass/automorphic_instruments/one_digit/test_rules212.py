"""Challenge answer isolation, ties, obstruction families and one-bit cost accounting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh test_rules212.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations, product
from random import Random
from unittest import TestCase, main

from band212 import path, routed
import reader208
import direct208
from choose212 import CUTOFF, K, SITES, action, batch, blockers, design, partition
from ambiguity210 import blockers as earlier
from gas_gap208 import CUTS
from menu210 import scores


class Rules(TestCase):
    def test_prior_panel_isolation(self):
        for file in ("t208_direct.json", "t210_search.json"):
            with self.assertRaises(ValueError):
                path(file)
        self.assertEqual(path("direct.json"), "t212_direct.json")
        self.assertEqual(path("t208_integrals.jsonl"), "t212_integrals.jsonl")
        with routed(direct208, reader208):
            self.assertEqual((reader208.CEILING, reader208.WIDTH, reader208.COUNT), (214,244,825))
            self.assertEqual(direct208.JOURNAL.name, "t212_integrals.jsonl")
        self.assertEqual(reader208.CEILING, 210)

    def test_answer(self):
        self.assertEqual(partition(0), [[0,1,2,3]])
        self.assertEqual(partition(7), [[3],[0,1,2]])
        choices = {frozenset(map(frozenset, partition(i))) for i in range(1, 8)}
        self.assertEqual(len(choices), 7)
        for c in (-1, 8, True):
            with self.assertRaises(ValueError):
                partition(c)

    def test_exact_cut_and_tie(self):
        data = [[CUTOFF]*4 for _ in SITES]
        p = design(data)
        self.assertEqual((p["code"], p["pair"], p["blockers"]), (1, [0,1], []))
        self.assertEqual(p["choices"][7]["by_length"], [0]*4)
        data[3][-1] += Q(1,10**66)
        self.assertEqual(action(data,7)["by_length"], [0,0,0,3])

    def test_pairwise_trap(self):
        values = [[1,0,1,1],[1,1,0,1],[1,1,1,0]]+[[1,0,0,0]]*4
        self.assertEqual(blockers(values), [[1,2,3]])
        values[1][3] = 0
        self.assertEqual(blockers(values), [[1,3]])
        p = design(values)
        self.assertEqual([i for i, r in enumerate(p["choices"]) if Q(r["bound"]) >= CUTOFF], [2,3,6,7])

    def test_no_second_site_inside_a_class(self):
        d = [[1,0,0,0],[0,1,1,1]]+[[0]*4]*5
        self.assertEqual(Q(action(d,7)["bound"]), 0)
        self.assertEqual(Q(action(d,1)["bound"]), 1)
        self.assertTrue(all(max(r[k] for r in d) > 0 for k in K))

    def test_exhaustive_obstruction_equivalence(self):
        for bits in product((0,1), repeat=8):
            t = [bits[:4], bits[4:]]+[(0,0,0,0)]*5
            self.assertEqual([[CUTS[k] for k in a] for a in blockers(t)], earlier(t))

    def test_independent_search(self):
        rng = Random(212)
        rows, values = [], []
        for _ in range(50):
            d = [[Q(rng.randrange(11))*CUTOFF/3 for k in K] for j in SITES]
            p = design(d)
            rows.append(dict(design=p))
            v = []
            for code, r in enumerate(p["choices"]):
                v.append(max(min(d[pair[code >> k & 1]][k] for k in K)
                             for pair in product(SITES, repeat=2)))
                self.assertEqual(Q(r["bound"]),v[-1])
            self.assertEqual(Q(p["pair_score"]), max(scores(d,m)[2] for m in combinations(SITES,2)))
            values.append(v)
        b = batch([None]+rows)
        self.assertEqual(b["available"],50)
        self.assertEqual(list(map(Q,b["values"])),list(map(min,zip(*values))))
        self.assertEqual(b["code"],max(range(1,8), key=lambda k:min(v[k] for v in values)))


if __name__ == "__main__":
    main()
