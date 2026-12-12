"""Boundary and information-flow checks for the adaptive run.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest test_adaptive
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 screen the stop rule and fixed arithmetic implementation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: small numerical and synthetic regression tests
"""
import unittest
from unittest.mock import patch

import numpy as np

import adaptive as a
from smoothing import sharper


class DecisionTests(unittest.TestCase):
    def test_inclusive_threshold(self):
        base = [1., 2., 3.]
        case = a.choose({4: base, 6: [1.004, 2., 3.]}.get)
        self.assertEqual(case["chosen"], 6)
        self.assertEqual(list(case["triples"]), ["4", "6"])

    def test_second_comparison_and_missing(self):
        tables = {4: [1., 2., 3.], 6: [1., 2., 3.004000001], 8: [1., 2., 3.005]}
        self.assertEqual(a.choose(tables.get)["chosen"], 8)
        tables[6] = []
        self.assertIsNone(a.choose(tables.get)["chosen"])

    def test_fourth_never_requested_on_rejected_prefix(self):
        consumed, calls = [], []

        class Toy:
            def __init__(self, values, rng):
                self.n = len(values)

            def roots(self, width, count):
                calls.append((self.n, width, count))
                return [1., 2., 3., 4.][:count] if self.n == 10 else [1., 2., 3.+width]

            def info(self):
                return {}

        def stream():
            for i in range(10):
                consumed.append(i)
                yield i
            raise AssertionError("Unrequested coefficient")

        with patch.object(a, "Instrument", Toy):
            out = a.observe(iter(stream()).__next__, None)
        self.assertEqual(out["budget"], 10)
        self.assertEqual(len(consumed), 10)
        self.assertEqual([x for x in calls if x[-1] == 4], [(10, 6, 4)])

    def test_abstain_at_cap(self):
        with patch.object(a, "Instrument") as toy:
            toy.return_value.roots.return_value = []
            toy.return_value.info.return_value = {}
            out = a.observe(iter(range(16)).__next__, None)
            self.assertEqual([x["budget"] for x in out["trace"]], list(a.PATH))
            self.assertIsNone(out["width"])
            self.assertFalse(out["prediction"])

    def test_old_width_agrees_with_unfactored_calculation(self):
        x = a.load(a.OBSERVATIONS)["streams"][0][:9]
        reader = a.Instrument(x, np.random.default_rng(1))
        self.assertEqual(reader.roots(4, 4), a.scan(sharper(reader.series, reader.r, extent=48)))
        spectrum = reader.series.evaluate(a.LINE)
        spectrum[[0, -1]] *= .5
        self.assertEqual((reader.r, reader.defect),
                         a.previous.ReflectionModel(a.KERNEL, a.LINE, spectrum).fit(152))


if __name__ == "__main__":
    unittest.main()
