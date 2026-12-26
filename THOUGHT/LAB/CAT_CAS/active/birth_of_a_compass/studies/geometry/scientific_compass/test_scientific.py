"""Focused checks of the evidence model, policy isolation and weighting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_scientific
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q6, Q31, Q32 and Q34 under changing evidence requirements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from random import Random
import unittest

from worlds import (PAIR, PILOT, Bench, Trial, act, draw, frame, measure, recode,
                    translate)
from votes import (LOW, HIGH, confidence, correct, coverage, dimension, histogram,
                   images, metrics, symmetry_count, vote)
from observers import Table, choices, observe, public_keys
from independent import group
from census import audit_small, catalogue, weigh
from evaluate import prior


class TestScientific(unittest.TestCase):
    def test_equality_inclusive(self):
        h = {F(2, 3): 48, F(1): 16}
        self.assertEqual(coverage(h, LOW), 1)
        self.assertEqual(coverage(h, F(667, 1000)), F(1, 4))
        self.assertEqual(correct(h, LOW), F(3, 4))
        self.assertEqual(coverage(h, HIGH), F(1, 4))

    def test_reversal(self):
        hist, utility, baseline, silent = prior(PILOT, PAIR)
        self.assertTrue(silent)
        self.assertEqual(utility[LOW], [F(1, 2), 1])
        self.assertEqual(utility[HIGH], [F(1, 2), F(1, 4)])
        self.assertEqual(baseline["fixed_oracle"], 1)
        self.assertEqual(baseline["R"], 1)
        self.assertEqual(baseline["E"], 2)
        self.assertEqual(baseline["information"], 0)
        self.assertEqual(baseline["negative_dissent"], 0)
        self.assertEqual([correct(h, F(1, 2)) for h in hist], [F(3, 4)]*2)
        values = [metrics(h, dimension((PILOT[0], a)), 6)
                  for h, a in zip(hist, PILOT[1:], strict=True)]
        self.assertAlmostEqual(values[1]["R"]/values[0]["R"], 3**0.5/0.27)

    def test_group_counts(self):
        rng = Random(31590)
        frames = group(4)
        for k in range(14):
            trial = draw(4, rng, "unrestricted", k)
            for l in (1, 2):
                src = trial.routes[:l]
                commuting = [m for m in frames if all(translate(a, m) == a for a in src)]
                self.assertEqual(len(commuting), symmetry_count(src))
                for i, j in combinations(range(4), 2):
                    expected = sum(act(m, trial.x)[i] == act(m, trial.x)[j] for m in commuting)
                    self.assertEqual(F(expected, len(commuting)), vote(images(src, (i, j)), trial.x))

    def test_receive(self):
        rng = Random(31591)
        for n in (6, 8, 10):
            for k in range(12):
                trial = draw(n, rng, "matching", k)
                replies = tuple(translate(a, trial.secret) for a in trial.routes)
                votes, _ = observe(trial, replies)
                for arm, p in zip(trial.routes[1:], votes, strict=True):
                    self.assertIn(confidence(p), histogram((trial.routes[0], arm), trial.pair))
                new, shifted = recode(trial.routes, trial.pair, frame(n, rng))
                self.assertEqual(public_keys(new, shifted), public_keys(trial.routes, trial.pair))

    def test_uniform_and_sampler_weights(self):
        _, sizes, groups, _ = catalogue(6)
        self.assertEqual(sizes, Counter({1: 14, 2: 39, 3: 12}))
        self.assertEqual(audit_small(sizes, groups, weigh(groups, sizes)), 2016)

    def test_no_threshold_leak(self):
        keys = public_keys(PILOT, PAIR)
        table = Table([(keys[0], F(1, 2)), (keys[0], HIGH), (keys[1], LOW)])
        before = table.export()
        low = choices((table,)*3, keys, LOW)
        high = choices((table,)*3, keys, HIGH)
        for name in ("reliability", "discovery"):
            self.assertEqual(low[name], high[name])
        self.assertEqual((low["adaptive"], high["adaptive"]), (1, 0))
        self.assertEqual(before, table.export())

    def test_switch_value(self):
        for a, b, c, d in product(range(6), repeat=4):
            gain = max(a, b)+max(c, d)-max(a+c, b+d)
            self.assertEqual(gain, max(0, min(a-b, d-c), min(b-a, c-d)))

    def test_dirty_tape(self):
        bench = Bench()
        trial = Trial(PILOT, PAIR, (1,)*6, (-3, 2, -5, 6, 1, 4))
        replies = measure(bench, trial, "test")
        self.assertEqual(bench.receipt()["disturbed"], 3*6*6*4)
        votes, _ = observe(trial, replies)
        self.assertIn(confidence(votes[1]), (LOW, HIGH))


if __name__ == "__main__":
    unittest.main()
