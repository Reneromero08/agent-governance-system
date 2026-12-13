"""Exercise decision boundaries, invalid fits and abstentions without a reference state.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import unittest
from unittest.mock import patch

import joint192 as j
from forecast192 import signature


def solution(y, defect):
    return dict(wide=dict(raw=[0, 0, y], defect=defect))


class Decisions(unittest.TestCase):
    def test_margin_and_sign(self):
        for y in (-7, 7):
            self.assertFalse(j.hecke(solution(y, 0)["wide"]))
        for y in ("7.01", "-7.01"):
            w = solution(y, 0)["wide"]
            self.assertEqual(j.hecke(w), [47])
            self.assertFalse(j.hecke(w, Q(1, 100)))
        for y in ("-7.02", "7.02"):
            self.assertEqual(j.hecke(solution(y, 0)["wide"], Q(1, 100)), [47])

    def plan(self, base, trial, control=False):
        with patch("joint192.initialize", return_value=base), \
                patch("joint192.global_wide", return_value=trial) as call:
            v = j.schedule(None, control)
        self.assertEqual(call.call_count, int(bool(v["H"] or v["D"] or control)))
        return v

    def test_extra_search(self):
        a, b = solution(0, j.LIMIT), solution(1, 0)
        self.assertEqual(self.plan(a, b)["selected"]["joint"], "original")
        self.assertEqual(self.plan(a, b, True)["selected"]["joint"], "original")
        bad = solution(-9, 0)
        v = self.plan(bad, a, True)
        self.assertEqual((v["selected"]["residual"], v["selected"]["joint"]), ("original", "wide"))

    def test_tie_and_tradeoff(self):
        a = solution(1, 2*j.LIMIT)
        v = self.plan(a, solution(2, 2*j.LIMIT), True)
        self.assertEqual((v["selected"]["joint"], v["selected"]["residual"]), ("original", "original"))
        v = self.plan(a, solution(9, 0), True)
        self.assertEqual((v["selected"]["joint"], v["selected"]["residual"]), ("original", "wide"))
        self.assertEqual(self.plan(a, solution(2, 0))["selected"]["joint"], "wide")

    def test_unresolved_violation(self):
        v = self.plan(solution(10, 2*j.LIMIT), solution(9, 0))
        best = v[v["selected"]["joint"]]
        row = dict(violations=j.hecke(best["wide"]), triple=dict(roots=[1, 2, 3]))
        for k in ("joint", "refit", "two"):
            self.assertEqual(signature(row, k), [])
        for k in ("original", "wide", "residual"):
            self.assertEqual(signature(row, k), [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
