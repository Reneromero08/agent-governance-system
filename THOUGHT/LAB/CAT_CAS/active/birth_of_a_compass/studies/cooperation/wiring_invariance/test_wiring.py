"""Challenge the three deployment models and the independent replay checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from itertools import combinations, product
import unittest

from converse import decode as audit_switch
from game import game
from layers import decode, markers, noiseless
from mobile import separated
from traces import play, shape, switching
from wire import Answer, Panel, bits


class Invariance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Panel(8)
        cls.w = (1 << 165) | (1 << 174)
        cls.charts = [[cls.p.readings(k, x//2, x%2) for x in range(16)] for k in bits(cls.w)]
        cls.low = (0, 1, 2, 3)

    def test_known_quartet_agrees_across_models(self):
        p = Panel(4)
        for mode in ("clean", "equal", "switch"):
            self.assertFalse(game(p, 1, (0, 2), 6, mode)[0])
            self.assertTrue(game(p, 1, (0, 2), 7, mode)[0])

    def test_pair_renaming_preserves_whole_tables(self):
        self.assertEqual(shape(self.p, self.w), shape(self.p, 1 | (1 << 9)))
        self.assertNotEqual(shape(self.p, self.w), shape(self.p, 1 | (1 << 12)))

    def test_switching_can_combine_distinct_static_histories(self):
        leaves = [Answer(i, 1, 1) for i in range(4)]
        tree = (6, 0, 4, (6, 1, 4, *leaves[:2]), (6, 1, 4, *leaves[2:]))
        for bad in (None, (6, 0), (6, 1), (6, 2)):
            options = list(switching(tree, self.charts, 3, bad))
            self.assertEqual({y for _, y in options}, set(range(4)))
            reference = set()
            for a, b in product(self.charts, repeat=2):
                u = int(a[3][6] == 2) ^ (bad == (6, 0))
                v = int(b[3][6] == 2) ^ (bad == (6, 1))
                reference.add((u, v))
            self.assertEqual(reference, {tuple(q[3] for q in path) for path, _ in options})
            self.assertEqual(len({play(tree, a[3], bad)[1].label for a in self.charts}), 2)

    def test_static_compatible_banks_can_all_fail(self):
        w = (1 << 51) | (1 << 264)
        static = list(self.p.placements(w, True))
        self.assertEqual(static, [(0, 1, 4, 5), (2, 3, 6, 7)])
        self.assertFalse(any(separated(self.p, w, low) for low in combinations(range(8), 4)))
        self.assertTrue(separated(self.p, self.w, self.low))

    def test_clean_equality_is_weaker_at_nine(self):
        self.assertTrue(game(self.p, self.w, self.low, 9, "clean")[0])
        self.assertFalse(game(self.p, self.w, self.low, 9, "equal")[0])

    def test_switching_counterexample_rejects_corruption(self):
        program, _ = game(self.p, self.w, self.low, 10, "switch", witness=True)
        bank = (3,)*4+(4,)*4
        tree, (_, changes) = audit_switch(program, bank, 10, self.charts)
        self.assertGreater(changes, 0)
        self.assertEqual({label for _, label in switching(tree, self.charts, 3, None)}, {3})
        self.assertNotEqual(*[play(tree, a[3], None)[0] for a in self.charts])
        with self.assertRaises(ValueError):
            audit_switch(program, bank, 9, self.charts)
        with self.assertRaises(ValueError):
            audit_switch(program[:-1]+(255,), bank, 10, self.charts)

    def test_base_case_has_no_external_guess(self):
        bank = (1,)*4+(2,)*4
        code = noiseless(self.p, self.w, bank)
        tree = decode(code, bank)
        for x in range(16):
            paths = list(switching(tree, self.charts, x, None))
            self.assertEqual(len(paths), 1)
            self.assertEqual(paths[0][1], x)
        with self.assertRaises(ValueError):
            decode(code+b"X", bank)
        with self.assertRaises(ValueError):
            decode(code, (0,)*8)

    def test_marker_boundary_exhausts_budget(self):
        self.assertEqual(markers(0), {"fallback": 16})
        self.assertEqual(markers(1), {"early": 16, "fallback": 256})
        # With two complete 16-bit layers the number of flipped pairs
        # is independent of the hidden setting.
        self.assertEqual(markers(2), {"early": 16*33, "fallback": 16*496})


if __name__ == "__main__":
    unittest.main()
