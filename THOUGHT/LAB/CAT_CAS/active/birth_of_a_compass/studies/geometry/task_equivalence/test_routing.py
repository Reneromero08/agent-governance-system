"""Challenge the independent certificate and its deployment on shuffled alphabets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B routing.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
import json
from pathlib import Path
from random import Random
import unittest

from discovery import infer
from retarget import PAIRS, Patch, align, build, route, shorten
from route_audit import audit_tree, verify
from selection import compile_plan
from test_decisions import shuffle


class Routing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = Path(__file__).resolve().parents[1]/"fault_depth"/"adaptive.json"
        cls.tree = json.loads(src.read_bytes())["policy"]
        cls.lib = build(cls.tree)

    def test_factorization(self):
        result = verify(self.tree, self.lib)
        self.assertEqual(result["profiles"], 7**15)
        self.assertEqual(result["checks"]["modes"], 106)
        self.assertGreater(result["checks"]["two_live"], 0)

    def damaged(self, edit):
        key = 0, PAIRS[0]
        patches = self.lib.patches.copy()
        patches[key] = edit(patches[key])
        verify(self.tree, self.lib._replace(patches=patches))

    def test_outside_change(self):
        def alter(patch):
            qs = patch.queries.copy()
            path = next(s for s, (_, c) in qs.items() if (c ^ 1) in range(1, 127))
            p, code = qs[path]
            qs[path] = p, code ^ 1
            return Patch(qs, patch.stops)

        with self.assertRaisesRegex(ValueError, "outside answer"):
            self.damaged(alter)

    def test_unsafe_cut(self):
        with self.assertRaisesRegex(ValueError, "another group's path"):
            self.damaged(lambda _: Patch({}, {"": 0}))

    def test_shuffled_mixed_tasks(self):
        seen = set()
        for seed in range(25):
            _, matrix = shuffle(seed)
            g = infer(matrix)
            chart = align(g)
            menus = [1 << t for t in range(62)]
            rng = Random(2782000+seed)
            for i in range(15):
                pair = rng.choice(PAIRS+((),))
                seen.add((i, pair))
                if pair:
                    x, y = (chart.tokens[i+16*r] for r in pair)
                    menus[x] |= 1 << y
            plan = compile_plan(g, menus)
            tree = route(self.lib, chart, plan)
            audit_tree(tree, matrix, menus, plan.additions)
            audit_tree(shorten(tree, matrix, menus), matrix, menus, plan.additions)
        self.assertGreater(len(seen), 90)

    def test_empty_and_full_purchase(self):
        _, matrix = shuffle(43)
        g = infer(matrix)
        chart = align(g)
        for constant in [True, False]:
            yes = [1 << (0 if constant else x) for x in range(62)]
            plan = compile_plan(g, yes)
            tree = shorten(route(self.lib, chart, plan), matrix, yes)
            audit_tree(tree, matrix, yes, plan.additions)
            if constant:
                self.assertEqual(tree, 0)
                self.assertFalse(plan.additions)
            else:
                self.assertEqual(len(plan.additions), 15)
                with self.assertRaisesRegex(ValueError, "Inventory"):
                    route(self.lib, chart, plan._replace(additions=()))
                with self.assertRaisesRegex(ValueError, "Unwitnessed"):
                    audit_tree(0, matrix, yes, plan.additions)
                with self.assertRaisesRegex(ValueError, "Illegal physical"):
                    audit_tree((tree[0], 1, *tree[2:]), matrix, yes, plan.additions)


if __name__ == "__main__":
    unittest.main()
