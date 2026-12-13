"""Check signal cancellation, negative controls, edge triggers and isolation of the 30-pair estimator.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_202.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import unittest
from unittest.mock import patch

import numpy as np

from band202 import check
from exact202 import rationals, solve
from fixed202 import fixed
from forecast202 import alarms
import monitor202
from predict53 import SIX, fit, prepare


class Projection(unittest.TestCase):
    def setUp(self):
        self.m = np.random.default_rng(5378).normal(size=(29, 5))
        self.noise = np.eye(29)
        self.noise[17:, 0] = np.arange(1, 13)/10

    def test_clean_signal(self):
        a, l, z, full, info = monitor202.project(self.m, self.noise)
        target = np.arange(1, 6)
        y = self.m@target
        self.assertLess(info["leakage"], 1e-12)
        self.assertGreater(np.linalg.norm(l), 1e-4)
        np.testing.assert_allclose(z@y[17:], 0, atol=1e-12)
        np.testing.assert_allclose(a@y[:17]-l@z@y[17:], target, atol=1e-11)
        np.testing.assert_allclose(full@y, target, atol=1e-11)

    def test_independent_noise(self):
        _, l, _, _, info = monitor202.project(self.m, np.eye(29))
        np.testing.assert_allclose(l, 0, atol=1e-14)
        np.testing.assert_allclose(info["risks"]["outer"], info["risks"]["monitor"], atol=1e-14)

    def test_correlated_noise(self):
        a, l, z, _, info = monitor202.project(self.m, self.noise)
        u = a@self.noise[:17]
        v = l@z@self.noise[17:]
        np.testing.assert_allclose((u-v)@v.T, 0, atol=1e-13)
        before, after, wrong = [np.sum(q*q, axis=1) for q in (u, u-v, u+v)]
        self.assertTrue(np.all(after < before))
        np.testing.assert_allclose(wrong-before, 3*(before-after), atol=1e-13)
        self.assertLess(info["pythagoras"], 1e-12)

    def test_no_rank(self):
        self.m[17:, 3] = self.m[17:, 0]
        with self.assertRaisesRegex(ValueError, "Inner rank"):
            monitor202.project(self.m, self.noise)

    def test_pivot(self):
        a = rationals(np.array([[0., 1.], [3., 2.]]))
        b = rationals(np.eye(2))
        self.assertTrue((a@solve(a, b) == b).all())


class Transfer(unittest.TestCase):
    def test_three_alarms(self):
        w = dict(edge=False, inferred=1.)
        t = dict(fit=dict(wide=w), ranks={"20": 2})
        self.assertEqual(alarms(t), [])
        w["edge"] = True
        self.assertEqual(alarms(t), ["edge"])
        w["inferred"] = 7.
        t["ranks"]["20"] = 1
        self.assertEqual(alarms(t), ["rank", "hecke", "edge"])

    def test_one_height(self):
        p = check("eleven.json")["packets"][0]
        d = check("predictions.json")["details"][0]
        saved = check("fixed53.json")["rows"][0]
        job = prepare((p, d))
        with patch.multiple(monitor202, TARGETS=SIX, kernel=fixed), \
                patch("builtins.open", side_effect=AssertionError("File input")), \
                patch("io.open", side_effect=AssertionError("File input")):
            result = fit(job)
        self.assertEqual(result["pairs"], 30)
        self.assertEqual(result, saved)


if __name__ == "__main__":
    unittest.main()
