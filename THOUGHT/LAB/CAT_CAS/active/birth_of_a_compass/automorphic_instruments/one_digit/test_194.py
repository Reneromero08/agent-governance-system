"""Test the trial charge, moving kernel, message boundaries and catalogue union.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest test_194
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import unittest

import numpy as np

from band194 import WIDTH
from catalogue194 import merge
from forecast194 import COUNT, Sweep, messages, span, warnings
from window import Dirichlet, ReflectionModel, grid
from digitbase import P
from joint192 import hecke


class Transfer(unittest.TestCase):
    def test_trial_charges(self):
        trials = [8+j/4 for j in range(COUNT)]
        self.assertEqual((trials[0], trials[-1]), (8., 196.))
        self.assertEqual(span(8.01, "moving"), 305)
        self.assertEqual(span(196, "moving"), 8*WIDTH)
        self.assertEqual(sum(2*span(r, "moving")+1 for r in trials), COUNT*(609+3617)//2)
        with self.assertRaises(ValueError):
            span(196.01, "moving")

    def test_three_kernels(self):
        # Analytic comparison on an invented packet. No catalogue needed.
        x = np.linspace(-.5, .6, 12)
        for arm in ("legacy", "moving", "fixed"):
            trial = Sweep(x, arm)
            for r in (8., 93.91, 196.):
                trial.calls = COUNT
                half = span(r, arm)
                line, kernel = grid(half/8, 8)
                v = Dirichlet(P, x).evaluate(line)
                v[[0, -1]] *= .5
                expect = ReflectionModel(kernel, line, v).defect(r)
                self.assertAlmostEqual(trial.defect(r), expect, places=12)

    def test_message(self):
        self.assertEqual(messages("0"), dict(predicted=6, possible=[5, 6]))
        self.assertEqual(messages("0.01")["possible"], [6])
        self.assertEqual(messages("-0.01")["possible"], [5, 6])
        self.assertEqual(messages("7"), dict(predicted=None, possible=[]))
        self.assertEqual(messages("-6.56"), dict(predicted=None, possible=[0]))
        self.assertEqual(messages("6.55"), dict(predicted=11, possible=[11]))
        for j in range(120):
            s = str((j+1)/20)
            self.assertEqual(messages(s)["predicted"]+messages("-"+s)["predicted"], 11)

    def test_exhaustion(self):
        t = dict(raw=[0, 0, 7.01], r=99.99000001, defect=.000001)
        self.assertTrue(warnings(100,t)["edge"])
        self.assertFalse(warnings(100,t)["D"])
        self.assertEqual(hecke(t), [47])
        self.assertEqual(hecke(t, Q(1, 100)), [])
        self.assertFalse(warnings(100, dict(t, r=99.99000002))["edge"])

    def test_no_discard(self):
        def entry(r, x):
            return dict(r=r, first=[x], second=[x])
        left = [entry(194.1, 1), entry(194.1002, -1)]
        right = [entry(194.1000001, 1), entry(195., 0)]
        out, pairs, flags = merge(left, right)
        self.assertEqual([q["r"] for q in out], [194.1, 194.1002, 195.])
        self.assertEqual(pairs["right_unpaired"], [1])
        self.assertFalse(flags)
        right[0]["second"] = [2]
        self.assertEqual(merge(left, right)[2][0]["reason"], "coefficient")


if __name__ == "__main__":
    unittest.main()
