"""Check timing, projection, stopping, pricing and forecast invariants.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset
"""
from fractions import Fraction as F
import unittest

import numpy as np

from origin_source import BLOCK, HORIZON, PANEL, borrow, read, rows
from four_bits import BASE, BROKEN, DEN, SAME
from observer_origin import alarm, verdict
from lap_law import INDEX, SIZE, WEIGHT, joint
from partial_observer import Q, decide, message, tables
from score_partial import gain
from trials_origin import monitoring, paid


class Origin(unittest.TestCase):
    def test_tape(self):
        raw = np.arange(24, dtype=np.uint8).reshape(2, 12)
        actual, record = borrow(raw, [9, 10])
        np.testing.assert_equal(raw, actual)
        self.assertEqual(record["before"], record["after"])

    def test_absolute_shift(self):
        for k in range(11):
            for r in (1, -1):
                i = (k+r) % 11
                self.assertEqual(INDEX[(1 << k)+(1 << i)], INDEX[3])
        self.assertNotEqual(INDEX[5], INDEX[3])
        self.assertEqual(SIZE[INDEX[5]], SIZE[INDEX[3]])

    def test_higher_moment(self):
        row = read("minimum.json")["cases"][1]
        gap = [F(a)-F(b) for a, b in zip(row["shared"], row["independent"])]
        self.assertGreater(gap[15], 0)
        for mask in (1, 2, 4, 8):
            self.assertTrue(all(gap[i] == -gap[i ^ mask] for i in range(16)))

    def test_change_mixture(self):
        # Accumulate each possible start separately in common integer units.
        for key, data in monitoring(5, 14).items():
            result = alarm(paid(data, (0, 99)))
            num, den = [1]*HORIZON, 1
            for k, z in enumerate(data, 1):
                up = down = 1
                for a, b in z:
                    up *= BROKEN[2*a+b]*DEN
                    down *= SAME[2*a+b]*BASE
                num = [v*(up if j < k else down) for j, v in enumerate(num)]
                den *= down
                if sum(num) >= 100*HORIZON*den:
                    break
            self.assertEqual(result["time"], k, key)
            self.assertEqual(result["bits"], 2*k*BLOCK)
            self.assertEqual(result["answer"] == "alarm", sum(num) >= 100*HORIZON*den)

    def test_ambiguous_rounded_odds(self):
        d = 2**130
        self.assertEqual(verdict([(100*d-1, d)]), ("?", 1))
        self.assertEqual(verdict([(d+1, 100*d)]), ("?", 1))
        self.assertEqual(verdict([(1, 5), (1, 20)]), ("I", 2))
        self.assertEqual(verdict([(10, 1), (10, 1), (1, 999)]), ("R", 2))

    def test_third_law(self):
        a, c, b = tables()
        i, j = INDEX[3], INDEX[5]
        self.assertEqual(WEIGHT[i], WEIGHT[j])
        self.assertEqual(c[i, i], c[i, j])
        self.assertEqual(b[i, i], b[i, j])
        self.assertGreater(a[i, i], 100*a[i, j])
        self.assertTrue(np.all(a.sum(axis=0) == c.sum(axis=0)))

    def test_conflict(self):
        self.assertEqual(decide(200, 1, 200), "?")
        self.assertEqual(decide(200, 1, 199), "R")
        self.assertEqual(decide(1, 200, 1), "C")
        self.assertEqual(decide(199, 1, 200), "I")
        self.assertIsNone(decide(1, 1, 1))

    def test_forecast(self):
        v = read("transfer.json")
        self.assertEqual(sum(message(4, 7, 2)), Q)
        self.assertEqual(gain([0, 0, Q], "I", v), 0)
        self.assertGreater(gain([0, Q, 0], "C", v), 0)
        self.assertLess(gain([Q, 0, 0], "C", v), 0)
        self.assertEqual(gain([Q, 0, 0], "I", v), -gain([Q, 0, 0], "R", v))

    def test_unseen(self):
        old = {(x["panel"], x["slot"]) for x in rows("choices.jsonl")}
        new = {(x["panel"], x["slot"]) for x in rows("new_paths.jsonl")}
        self.assertFalse(old & new)
        self.assertEqual(len(new), 44*PANEL)

    def test_exact_tables(self):
        a, b, den = joint(12, 3)
        self.assertEqual(a.sum(), den)
        self.assertEqual(b.sum(), den)
        self.assertFalse((a == b).all())
        self.assertTrue((a > 0).all() and (b > 0).all())
