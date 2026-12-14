"""Independent controls and exact frozen-policy replay for MEM-02."""
from collections import Counter
from fractions import Fraction
from itertools import product
import unittest


class MemoryTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Numerical probes require NumPy")
        if __package__:
            from . import decision_memory as d, memory_basis as b
        else:
            import decision_memory as d
            import memory_basis as b
        self.b, self.d, self.np = b, d, np

    def test_packed_rows_reject_lossy_conversions(self):
        np = self.np
        for data in (np.array([[-1], [2**32 - 1]]), np.array([[0], [2**32]], dtype=np.uint64),
                     [[0.5], [0.0]], [1, 2], [[], []]):
            with self.assertRaises(ValueError):
                self.d.classes(data)
        count, ids = self.d.classes([[0], [2**32 - 1], [0]])
        self.assertEqual(count, 2)
        self.assertEqual(ids[0], ids[2])
        self.assertNotEqual(ids[0], ids[1])

    def test_all_transfers(self):
        b = self.b
        self.assertIn("frequency.json", b.check_reference())
        result = b.verify()
        self.assertEqual(result["ranks"], {0: 50, 1: 240, 2: 598, 3: 890, 4: 868, 5: 776, 6: 96})
        self.assertEqual((result["updates"], result["transfers"]), (42216, 168864))

    def test_literal_weights_and_update(self):
        b, np = self.b, self.np
        for prefix in ((), (0, 1, 0), (0, 5, 8, 11, 0), *self.d.LATE):
            for e in range(12):
                h = prefix+(e,)
                s = b.support(tuple(sorted(set(h))))
                frame = b.basis(s)
                code = sum(int(frame.codes[i]) for i in h)
                exponents = frame.powers(np.array([code]), len(h))[0]
                weights = np.zeros(70, dtype=np.int64)
                weights[list(s)] = 1 << exponents
                np.testing.assert_array_equal(weights, np.prod(b.ARITY[:, h], axis=1))

    def test_short_game_and_bad_keys(self):
        result = self.d.solve(4)
        self.assertEqual(result["settled"], 409392)
        self.assertEqual([r["fixed"] for r in result["layers"]], [1, 12, 78, 298])
        page = self.d.Page(self.np.array([0, 5]), None, None, None)
        for code in (-1, 1, 6):
            with self.assertRaisesRegex(ValueError, "Unknown posterior"):
                page.locate(self.np.array([code]))

    def test_equal_future_decisions_need_not_give_equal_predictions(self):
        # Count compatible raw events by direct enumeration, without projections.
        b = self.b
        probabilities = []
        for h in self.d.LATE:
            weights = []
            for w in b.WORLDS:
                paths = 1
                for e in h:
                    paths *= len(set(b.EDGES[e]).intersection(w))
                weights.append(paths)
            outcomes = Counter()
            for w, weight in zip(b.WORLDS, weights):
                for x, bit in product(w, (1, 2, 4)):
                    outcomes[tuple(sorted((x, x ^ bit)))] += weight
            probabilities.append(Fraction(outcomes[(0, 1)], sum(outcomes.values())))
        self.assertEqual(probabilities, [Fraction(5, 36), Fraction(3, 20)])

    def test_full_game(self):
        result = self.d.solve()
        self.assertEqual(result["settled"], 208322245408915168754730)
        data = result["layers"]
        for key, total, peak in (("next_action", 375725, 61048), ("fixed", 13609241, 3568854),
                                 ("late", 19329611, 5410503), ("posterior", 44159047, 13756791)):
            counts = [r[key] for r in data]
            self.assertEqual((sum(counts), max(counts)), (total, peak))
        self.assertEqual(next(r["t"] for r in data if r["fixed"] < r["posterior"]), 9)
        self.assertEqual(next(r["t"] for r in data if r["late"] < r["posterior"]), 10)


if __name__ == "__main__":
    unittest.main()
