"""Boundary and failure checks for the two one-digit trials.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest test_choice
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from copy import deepcopy
from fractions import Fraction as Q
from itertools import product
import unittest
from unittest.mock import patch

from digitbase import P, check, digit, micro, midpoint, seven
from choose188 import loan, pick
from check_guard import Enclosure
from grade188 import empty, grade_nodes
from forecast188 import refine
from verify188 import optimal
from reopen import LIMIT, restart
from score190 import action


class Quantization(unittest.TestCase):
    def test_digit_cardinality(self):
        # Include a negative center, half ties, the center and both edges.
        for q in (-1974162, -1, 0, 597121):
            xs = [Q(q, 10**6)+Q(k, 10**8) for k in range(-50, 50)]
            self.assertEqual({micro(x) for x in xs}, {q})
            self.assertEqual({digit(x, q) for x in xs}, set(range(10)))
            self.assertEqual({seven(x, q) for x in xs}, set(range(-5, 6)))
            for x in xs:
                j = digit(x, q)
                self.assertLessEqual(abs(x-Q(20*q+2*j-9, 20_000_000)), Q(1, 20_000_000))
                self.assertEqual(micro(midpoint(q, j)), q)
            with self.assertRaises(ValueError):
                digit(Q(2*q+1, 2_000_000), q)
            with self.assertRaises(ValueError):
                midpoint(q, 10)

    def test_one_change(self):
        for p, reply in product(P, range(10)):
            v = refine([0]*12, p, reply)
            self.assertEqual([j for j, z in zip(P, v) if z != 0], [p])

    def test_cancellation_and_ties(self):
        fixed = [3, 2]+[0]*10
        actual = [3-3, 2]+[0]*10
        self.assertEqual((pick(fixed), pick(actual)), (0, 1))
        self.assertEqual(pick([1, -1]+[0]*10), 0)
        self.assertEqual(optimal(actual, 3)["after"], .1)
        with self.assertRaises(ValueError):
            optimal(actual, 2)

    def test_arbitrary_three_reply_channel(self):
        # Four equally spaced possibilities in [-3,3]. Any assignment
        # of them to three symbols leaves 2 units of variation in x.
        for code in product(range(3), repeat=4):
            cells = [[x for x, k in zip((-3, -1, 1, 3), code) if k == j] for j in set(code)]
            self.assertGreaterEqual(max(max(cell)-min(cell) for cell in cells), 2)


class Reader(unittest.TestCase):
    def test_no_improvement(self):
        x = [1.]*12
        _, receipt = loan(x)
        initial = dict(receipt=receipt, narrow=dict(r=9.), wide=dict(defect=LIMIT, r=9., raw=[1.]*3))
        with patch("reopen.search", side_effect=AssertionError("Unexpected restart")):
            result, log = restart(x, initial, 190)
        self.assertFalse(action(initial, result, log))
        initial["wide"]["defect"] = 2*LIMIT
        with patch("reopen.search", return_value=(100., .01)), \
                patch("reopen.fit_local", return_value=dict(initial["wide"], r=100.)):
            result, log = restart(x, initial, 190)
        self.assertTrue(action(initial, result, log))
        self.assertFalse(log["changed"])
        with self.assertRaisesRegex(ValueError, "trigger"):
            action(initial, result, dict(log, attempted=False))

    def test_empty_wave_is_scored(self):
        pred = check("predictions.json")["outcomes"]
        f = next(v for v in pred if v["screen"]["count"] == 0)
        w = Enclosure(f["b"])
        z = dict(roots=[], resolved=[])
        self.assertEqual(empty(w, f["screen"], z), [])
        bad = deepcopy(f["screen"])
        bad["leaves"][0][5] = 0
        with self.assertRaises(ValueError):
            empty(w, bad, z)
        wave = [dict(index=1, first_three=[1., 2., 3.]), dict(index=2, first_three=[2., 3., 4.])]
        pairs = dict(pairs=[[1, 1]], eligible=[[1, 1, 0]])
        score = grade_nodes([[], [2., 3., 4.]], pairs, [[], [2., 3., 4., 5.]], wave,
                            [dict(index=1), dict(index=2)], {2: [2, 3, 4, 5]}, set())
        self.assertEqual((score["correct"], score["end_to_end"], score["empty"]), (1, 1, [1]))


if __name__ == "__main__":
    unittest.main()
