"""Protect anonymization, relational order, abstention and transport.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock
"""
from fractions import Fraction as F
import unittest

import numpy as np

from stride_source import borrow, read
from audit_stride import interface
from operations import dictionary, generate, operations, vocabulary
from population_stride import exact_projector, counterexample
from relations import Moments, consistent, infer, subsets
from score_stride import maps, score
from translate_stride import expected


class Stride(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(interface()["operations.py"], ["itertools"])

    def test_receipts(self):
        v = np.arange(45, dtype=np.uint8).reshape(3, 15)
        result, receipt = borrow(v, [792373, 101])
        self.assertEqual(receipt["before"], receipt["after"])
        np.testing.assert_equal(result, v)

    def test_counts(self):
        rng = np.random.default_rng(31031)
        bits = rng.integers(2, size=(259, 2, 11), dtype=np.uint8)
        stats = Moments()
        stats.add(bits[:103])
        stats.add(bits[103:])
        for k, hist in stats.cross.items():
            x, y = (np.stack([np.prod(v[:, list(s)], axis=1, dtype=np.int64)
                              for s in subsets(k)], axis=1) for v in (bits[:, 0], bits[:, 1]))
            np.testing.assert_array_equal(hist, x.T @ y)

    def test_incidence(self):
        for k in (1, 2, 3):
            p, _ = exact_projector(k)
            a = np.array([[int(set(t) <= set(s)) for s in subsets(k)] for t in subsets(k-1)])
            self.assertFalse(np.any(a @ p))

    def test_empty_and_zero_variance(self):
        data = Moments()
        with self.assertRaises(ValueError):
            infer(data)
        data.add(np.zeros((128, 2, 11), dtype=np.uint8))
        self.assertEqual(infer(data)["states"], ["independent"]*4)

    def test_never_truncate(self):
        full = np.ones((55, 55), dtype=bool)
        self.assertEqual(consistent(2, full, answer_limit=1), ([], "limit"))
        self.assertEqual(consistent(2, full, node_limit=2), ([], "limit"))
        self.assertEqual(consistent(2, ~full), ([], "empty"))

    def test_relabel(self):
        rng = np.random.default_rng(909)
        a, b = rng.permutation(11).tolist(), rng.permutation(11).tolist()
        observed = operations(["all"]*3+[maps("Stride", a, b)])
        self.assertEqual(observed["tables"], [expected(a), expected(b)])
        self.assertEqual(observed["order"], 3)
        self.assertIsNone(operations(["all"]*4)["tables"])
        self.assertIsNone(operations(["all"]*3+[maps("Turn")])["tables"])

    def test_two_names(self):
        m = expected(list(range(11)))
        n = expected([3, 5, 8, 0, 2, 1, 9, 7, 10, 4, 6])
        possible = vocabulary(m, n)
        self.assertEqual(len(possible), 110)
        self.assertEqual(len({x for x in possible if x[0] == 3}), 10)
        self.assertEqual(dictionary(m, n, (0, 3), (3, 0)), (3, 5, 8, 0, 2, 1, 9, 7, 10, 4, 6))
        with self.assertRaises(ValueError):
            generate(m, 0, 0)

    def test_directed(self):
        for k in (4, 5):
            best, reduced = score(maps("Turn"), maps("Flip"), k)
            self.assertGreater(best, reduced)
            self.assertLess(score("independent", maps("Stride"), k)[1], 0)

    def test_six_bits(self):
        data = read("population.json")
        for kind in ("turn", "stride"):
            h = data[kind]
            a, b = h["masses"]
            d, e = h["totals"]
            gaps = [F(x, d)-F(y, e) for x, y in zip(a, b)]
            for i in range(6):
                self.assertTrue(all(gaps[j]+gaps[j ^ (1 << i)] == 0 for j in range(64)))
            self.assertGreater(gaps[63], 0)

    def test_hidden_fourth_order(self):
        x = counterexample()
        self.assertEqual(x["restrictions"], 231)
        self.assertEqual(F(x["mixed_variation"]), F(1, 2))
