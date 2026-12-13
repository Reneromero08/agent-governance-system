"""Guard against policy tuning on the test events and step selection errors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_policy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from itertools import combinations_with_replacement
import unittest

import numpy as np

from validation_source import read
from fit_policy import optimize
from freeze_policy import HELD, change
from freeze_guard import FRESH
from freeze_teams import EVENTS
from score_validation import G


class PolicyTests(unittest.TestCase):
    def test_disjoint(self):
        self.assertEqual(list(EVENTS)+list(FRESH)+list(HELD), list(range(768)))
        self.assertEqual([len(a) for a in (EVENTS, FRESH, HELD)], [256]*3)

    def test_monotone_fit(self):
        rng = np.random.default_rng(101451)
        for _ in range(18):
            tables = rng.integers(0, 5, size=(4, 6, 2))
            tables[:, 0, :] = 0
            tables = tables.tolist()
            candidates = []
            for path in combinations_with_replacement(range(6), 4):
                points = [t[j] for t, j in zip(tables, path)]
                gain, fee = map(sum, zip(*points))
                if fee <= 6:
                    candidates.append((-gain, fee, path))
            self.assertEqual(optimize(tables, 6), min(candidates))

    def test_tie_breaks(self):
        table = [[0, 0], [23, 3], [23, 2], [23, 2]]
        self.assertEqual(optimize([table], 4), (-23, 2, (2,)))
        self.assertEqual(optimize([table], 1), (0, 0, (0,)))

    def test_inclusive_cut(self):
        v = [1]+[0]*10
        self.assertEqual(change(v, G, [1792], [2, 7]), 2)
        self.assertEqual(change(v, G, [1791], [2, 7]), 7)

    def test_training_cap(self):
        data = read("policy.json")
        self.assertEqual(sum(data["counts"].values()), 31*256)
        self.assertEqual(data["cap"], 4*data["equal_harm"]//5)
        for fit in data["fits"].values():
            self.assertLessEqual(fit["harmful"], data["cap"])
            self.assertEqual(fit["steps"], sorted(fit["steps"]))


if __name__ == "__main__":
    unittest.main()
