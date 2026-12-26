"""Regression and falsification checks for calibration, phase and forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring
"""
from fractions import Fraction as F
from itertools import permutations
import unittest

import numpy as np

from repair_source import read, rows
from blind_maps import alternating, candidates, image_table, response
from learner_repair import Instrument, Observer, Q, channel, rounded
from score_repair import price
from support_repair import accepted, calibrate, healthy
from world_repair import lower, orbit, private


class RepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prior, _ = lower()
        cls.sensor = Instrument(cls.prior)
        cls.table = image_table(11, cls.sensor.family)

    def test_small_all_different(self):
        possible = [f for f in permutations(range(4)) if
                    sum(1 << x for x in f[:2]) in {3, 10} and f[3] != 3]
        self.assertEqual(candidates(4, {3: {3, 10}, 8: {1, 2, 4}}), possible)

    def test_odd_cycle(self):
        with self.assertRaisesRegex(ValueError, "odd cycle"):
            alternating(3, [(0, 1), (0, 2), (1, 2)])

    def test_nonuniform_center(self):
        prior = self.prior.copy()
        prior[1] = self.prior[1].copy()
        prior[1][1] += F(1, 1000)
        prior[1][2] -= F(1, 1000)
        with self.assertRaisesRegex(ValueError, "Base mass"):
            Instrument(prior)

    def test_opposite_interventions(self):
        s = self.sensor
        self.assertEqual((s.action, s.dim), (85, 11))
        self.assertEqual((sum(s.sign == 1), sum(s.sign == -1)), (8, 8))
        self.assertEqual((s.sign[85], s.sign[86], s.sign[15]), (1, -1, 0))

    def test_erasure(self):
        s = self.sensor
        full = response(self.table[s.action], s.basis)[2]
        small = response(orbit()[self.table[s.action]], s.basis)[2]
        self.assertEqual(np.linalg.matrix_rank(full.astype(float)), 11)
        self.assertEqual(np.linalg.matrix_rank(small.astype(float)), 1)
        # Coordinates returned by the learner may flip signs or permute.
        col = small[np.any(small, axis=1)][0]
        v = np.sign(col)*np.array([1, -1]*5+[0])
        self.assertTrue((full @ v).any())
        self.assertFalse((small @ v).any())

    def test_prior_from_adaptive_choices(self):
        for p in (132, 261):
            prior, _ = lower(*private(p))
            paid = []
            def ask(s, n):
                paid.append((s.bit_count(), n))
                return set(prior[s])
            model = calibrate(ask, {})
            self.assertEqual(paid, [(2, 1536)]*55+[(3, 384)])
            self.assertEqual(healthy(model.family), prior)

    def test_empty_measurements(self):
        with self.assertRaisesRegex(ValueError, "Empty pair"):
            calibrate(lambda *_: set(), {})

    def test_thresholds_and_weight(self):
        a = np.zeros((4, 11, 32), dtype=np.uint8)
        a[:, :2, :8] = 1
        a[0, 4, :3] = 1
        a[1, 4, :4] = 1
        a[2, 4, :8] = 1
        a[3, 0, 7] = 0
        self.assertEqual(accepted(3, a), ({3}, 1))

    def test_channel_normalization(self):
        m = np.zeros((2048, 2), dtype=np.int64)
        m[0] = [1, 1]
        m[-1] = [1, -1]
        a, d = channel(m)
        self.assertEqual(a[:, 0].sum(), 2*d)
        self.assertEqual(a[:, 1].sum(), 0)
        self.assertGreater(a[0, 1], 0)
        self.assertLess(a[-1, 1], 0)

    def test_first_block_has_no_evidence(self):
        o = Observer(self.sensor)
        o.collect(np.full(32, self.sensor.action), np.zeros((32, 11, 12), dtype=np.uint8))
        self.assertEqual(o.lo, o.hi)
        self.assertFalse(o.stop)
        self.assertEqual(o.forecast()["weights"], [0]*11)

    def test_noninformative(self):
        o = Observer(self.sensor)
        o.collect(np.full(32, 15), np.ones((32, 11, 12), dtype=np.uint8))
        self.assertEqual(o.good, 0)
        self.assertFalse(o.total.any())

    def test_clip_and_price(self):
        self.assertEqual([rounded(i, 2*Q) for i in (-9*Q, -1, 1, 9*Q)], [-Q, -1, 1, Q])
        y = np.full(11, Q)
        best, gain = price(y, y)
        self.assertEqual(gain, best)
        self.assertGreater(best, 0)
        self.assertEqual(price(y, -y)[1], -3*best)

    def test_calibration_cost_and_restoration(self):
        for r in rows("new_forecasts.jsonl"):
            self.assertEqual(r["cost"], (55*1536+384)*352)
            for t in r["receipts"]:
                self.assertEqual(t["tape"]["before"], t["tape"]["after"])
                self.assertEqual(t["tape"]["bytes"], 352*t["trials"])

    def test_early_harm_is_retained(self):
        data = read("scores.json")["cases"]["local"]["designed"]
        self.assertLess(F(data["256"]["gain"]), 0)
        self.assertLess(data["stopped"]["positive"], data["stopped"]["alarms"])
        self.assertEqual(data["2048"]["positive"], data["2048"]["alarms"])


if __name__ == "__main__":
    unittest.main()
