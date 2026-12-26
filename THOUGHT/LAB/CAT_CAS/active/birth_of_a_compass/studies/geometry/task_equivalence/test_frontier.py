"""Challenge both sides of the placement boundary and the anonymous observable.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B frontier.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from itertools import combinations
from random import Random
import unittest

from discovery import infer
from exclusion import certificate, possible, start
from nine import easy, profiles, search
from profile_audit import exclusions, overlaps, witnesses
from quotient import compile_nine
from retarget import align, PAIRS
from route_audit import audit_tree
from selection import compile_plan
from test_decisions import shuffle


class Frontier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shapes = [x for k in range(4) for x in profiles(k)]
        cls.trees = {x: search(x) for x in cls.shapes if easy(x)}

    def test_losing_table(self):
        rows = certificate([x for x in self.shapes if not easy(x)])
        result = exclusions(rows)
        self.assertEqual(result["placements_3"], 455)
        self.assertEqual(result["placements_2"], 45)
        with self.assertRaises(ValueError):
            exclusions(rows[1:])

    def test_first_split_needed(self):
        for hard in [(1, 5), (1, 9)]:
            self.assertTrue(possible(start(hard), 9))
            self.assertFalse(possible(start(hard), 9, True))
        self.assertFalse(possible(start((0, 3)), 9))

    def test_tree_and_corruption(self):
        self.assertEqual(witnesses(self.trees)["placements_2"], 60)
        with self.assertRaises(ValueError):
            witnesses({**self.trees, (): 0})

    def test_all_winning_placements(self):
        rng = Random(2881000)
        count = 0
        for h in range(3):
            for hard in combinations(range(15), h):
                if not easy(hard):
                    continue
                _, matrix = shuffle(2882000+count)
                g = infer(matrix)
                chart = align(g)
                menus = [1 << x for x in range(62)]
                for i in range(15):
                    if i not in hard:
                        x, y = (chart.tokens[i+16*j] for j in rng.choice(PAIRS))
                        menus[y] = menus[x]
                plan = compile_plan(g, menus)
                tree = compile_nine(self.trees, chart, plan)
                audit_tree(tree, matrix, menus, plan.additions)
                count += 1
        self.assertEqual(count, 76)

    def test_overlap_invariance(self):
        for index in range(8):
            g = infer(shuffle(2883000+index)[1])
            report = overlaps(g, align(g))
            self.assertEqual(sum(v[9] for v in report["anchor_sum"].values()), 60)
            for result in report["mutual"].values():
                self.assertEqual(result[9]*3, result[10]*4)


if __name__ == "__main__":
    unittest.main()
