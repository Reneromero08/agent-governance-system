"""Challenge both decision orders, sharp loss, edge accounting, thresholds and menu custody.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh test_game210.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import product
import unittest

from band210 import check
from batch210 import SECONDARY, union
from game210 import SITES, best_sets, game, mask, signature, stability
from menu210 import scores, select
from retry210 import advance


def two(x, y, z, w):
    return [list(map(Q, t)) for t in [[x, y, x, y]]+[[z, w, z, w]]*6]


class Game(unittest.TestCase):
    def test_exhaustive(self):
        for v in product((0, 1, 2), repeat=4):
            t = two(*v)
            h = signature(t)
            a, b = Q(h["a"]), Q(h["b"])
            self.assertEqual(2*Q(h["radius"]), b-a)
            self.assertEqual(h["obstructed"], a < 1 <= b)
            self.assertEqual(a == b, any(
                min(t[j]) == t[j][k] == max(r[k] for r in t) for j in range(2) for k in range(2)))

    def test_mixed(self):
        t = two(0, 1, 1, 0)
        h = signature(t)
        self.assertEqual((h["radius"], h["pivot"]), ("1/2", "1/2"))
        self.assertTrue(all(mask(t, [0, 1])))
        self.assertTrue(all(not all(mask(t, [j])) for j in SITES))
        self.assertEqual(scores(t, (0, 1)), (0, 0, 1))
        self.assertEqual(best_sets([t]), {"single": [], "all": [(0, j) for j in range(1, 7)]})

    def test_policy(self):
        tables = [two(1, 1, 0, 0), two(0, 0, 1, 1)]
        menus, pairs = select(tables)
        self.assertEqual(menus["2"]["single"]["selection"], [0, 1])
        self.assertEqual(menus["2"]["all"]["menu"], [0, 1])
        self.assertTrue(all(t["menu"] == [0, 1] for t in pairs))

    def test_shift(self):
        p = two(2, 2, 2, 2)
        for u in range(5):
            low = two(u, u, u+4, u+4)
            v = stability(p, low, 0)
            self.assertEqual((v["span"], v["lost"]), ("4", "4"))
            if u == 0:
                self.assertEqual(v["e"], "2")
        with self.assertRaises(ValueError):
            stability(p, low, 1)

    def test_invalid(self):
        for t in (two(1, 2, 1, 2)[:-1], two(-1, 2, 3, 4), [[1.]*4]*7):
            with self.assertRaises(ValueError):
                game(t)

    def test_stop(self):
        def mock(r):
            return dict(alarms=["edge"], fit={"wide": {"r": r}, "global_r": r})
        first = mock(72.)
        self.assertEqual(advance([], mock)["steps"], [])
        self.assertEqual(len(advance([first], mock)["steps"]), 8)
        def step(r, alarms):
            return dict(mock(r), alarms=alarms)
        self.assertTrue(advance([first], lambda r: step(r, []))["accepted"])
        rec = advance([first], lambda r: step(r, ["rank", "edge"]))
        self.assertFalse(rec["accepted"])
        self.assertEqual(len(rec["steps"]), 1)

    def test_groups(self):
        for name in ("predictions.json", "extension.json"):
            orig, sup = check(name)["rows"], union(name)["rows"]
            if isinstance(orig, dict):
                orig, sup = orig["fixed"], sup["fixed"]
            changed = tuple(i for i, (a, b) in enumerate(zip(orig, sup, strict=True)) if a != b)
            self.assertEqual(changed, SECONDARY)


if __name__ == "__main__":
    unittest.main()
