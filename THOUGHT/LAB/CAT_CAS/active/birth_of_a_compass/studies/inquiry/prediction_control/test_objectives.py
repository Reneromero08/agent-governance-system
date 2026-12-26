"""Independent checks on withheld data, exact expectations and registered comparisons.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_objectives
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 cross-objective prediction and control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from dataclasses import replace
import json
import unittest

import numpy as np

from apparatus import STATES, build, episodes, signs
from evaluate import calibration, expected, learn, score_tasks
from population import HORIZONS, partitions
from run import RESULT


class Objectives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = build(1210000)
        cls.report = json.loads(RESULT.read_bytes())

    def test_balanced_private_episodes(self):
        w = self.w
        for design in ("random", "even", "anchor"):
            train, test = w.split(design)
            self.assertFalse(set(train) & set(test))
            for split in (train, test):
                self.assertEqual(set(split), set(15-split))
            for n in (6000, 1200):
                x, a, r = episodes(w, train, 4, 15, 11, n)
                xp, y = episodes(w, train, 4, 0, 10, n)
                self.assertFalse(np.array_equal(x, xp))
                self.assertEqual(set(xp), set(train))
                self.assertEqual(set(x), set(train))
                self.assertTrue(np.isin(r, [0, .25, .5, .75, 1]).all())
                self.assertTrue(np.isin(y, [-1, 1]).all())
                for i in train:
                    self.assertEqual(int((xp == i).sum()), n//len(train))
                    self.assertEqual(int((x == i).sum()), n//len(train))
                    self.assertEqual(int(a[x == i].sum()), 0)

    def test_unseen_rows_cannot_affect_fit(self):
        w = self.w
        train, test = w.split("random")
        p, c = learn(w, train, 4, 15, False)
        changed = replace(w, a=w.a.copy(), b=w.b.copy(), tokens=())
        for channel, support in zip((changed.a, changed.b), w.supports, strict=True):
            channel[test] = 0
            channel[:, sorted(set(STATES) - set(support))] = 0
        q, d = learn(changed, train, 4, 15, False)
        np.testing.assert_array_equal(p.read(w.a), q.read(w.a))
        np.testing.assert_array_equal(p.head, q.head)
        np.testing.assert_array_equal(c.weights, d.weights)

    def test_separate_supervision(self):
        w = self.w
        train, _ = w.split("random")
        p, c = learn(w, train, 4, 15, False)
        q, _ = learn(replace(w, goal=-w.goal), train, 4, 14, True)
        _, d = learn(replace(w, polarity=-w.polarity), train, 4, 15, False)
        np.testing.assert_array_equal(p.read(w.a), q.read(w.a))
        np.testing.assert_array_equal(p.head, q.head)
        np.testing.assert_array_equal(c.weights, d.weights)

    def test_bit_polarity_transfer(self):
        w = self.w
        train, test = w.split("random")
        p, _ = learn(w, train, 4, 15, False)
        u = p.read(w.a)[:, 0].astype(int)
        data = score_tasks(w, train, test, 4, 15, p, u, 1-u)
        self.assertEqual(data["p_cost"], 0)
        self.assertEqual(data["c_cost"], 0)

    def test_full_transition_matrix(self):
        # Independently sum probability over future signs. Reverse by permuting
        # matrix rows, without using the closed-form correlation or action formula.
        w = self.w
        z = w.latent
        rates = np.array([.04, .15, .27, .40])
        matrix = np.where(z[:, None] == z[None, :], 1-rates, rates).prod(axis=2)
        reward = (z == w.goal).mean(axis=1)
        for h in HORIZONS:
            move = np.linalg.matrix_power(matrix, h)
            for mask in (14, 15):
                flip = z * ([-1]*4 if mask == 15 else [1, -1, -1, -1])
                index = [np.flatnonzero((z == row).all(axis=1)).item() for row in flip]
                mu, fixed, swing = expected(w, h, mask)
                np.testing.assert_allclose(mu, move @ w.target(z), atol=1e-14, rtol=0)
                np.testing.assert_allclose(fixed+swing, move @ reward, atol=1e-14, rtol=0)
                np.testing.assert_allclose(fixed-swing, move[index] @ reward, atol=1e-14, rtol=0)

    def test_transfer_by_direct_summation(self):
        rows = self.report["rows"]["even"]
        for row in rows:
            if not row["reversed_on_test"]:
                continue
            w = build(row["seed"])
            z = w.latent
            rates = np.array([.04, .15, .27, .40])
            drift = np.where(z[:, None] == z[None, :], 1-rates, rates).prod(axis=2)
            move = np.linalg.matrix_power(drift, 4)
            train, test = w.split("even")
            u, v = ((row[key] >> np.arange(16)) & 1 for key in ("p", "c"))
            heads = calibration(w, train, 4, 15, u, v)
            for bit, (pred, policy), pkey, ckey in zip(
                    (u, v), heads, ("p_self", "p_cross"), ("c_cross", "c_self"), strict=True):
                delta = pred[bit[test], None, :] - w.target(z)[None, :, :]
                loss = (move[test] * np.mean(delta**2, axis=2)).sum(axis=1).mean()
                start = np.where(policy[bit[test]] == 1, test, 15-test)
                value = (move[start] @ (z == w.goal).mean(axis=1)).mean()
                self.assertAlmostEqual(loss, row[pkey], places=11)
                self.assertAlmostEqual(value, row[ckey], places=11)

    def test_population(self):
        choices = partitions()
        self.assertEqual(len(np.unique(choices, axis=0)), 32767)
        self.assertTrue((choices[:, 0] == 0).all() and choices.any(axis=1).all())
        for h in HORIZONS:
            data = self.report["population"]["horizons"][str(h)]
            self.assertEqual(data["mismatches_per_goal"]["15"], 4 if h == 1 else 0)
            self.assertEqual(data["matched"], 96 if h == 1 else 128)
            # Independently compare with the sum of all other actuated weights.
            w = np.array([92, 70, 46, 20])**h
            for i in range(1, 16):
                weights = w * (signs(i) < 0)
                dominates = weights[0] > weights[1:].sum()
                self.assertEqual(data["by_actuator"][str(i)], 16 if dominates else 0)

    def test_registration(self):
        s = self.report["summary"]
        self.assertLessEqual(s["h1"]["agree"], 2)
        self.assertGreaterEqual(s["h4"]["agree"], 30)
        self.assertLessEqual(s["disabled"]["agree"], 2)
        self.assertLessEqual(s["shuffled"]["agree"], 8)
        self.assertGreaterEqual(s["even"]["train_agree"], 30)
        self.assertLess(s["even"]["agree"], 26)
        self.assertGreaterEqual(s["anchor"]["agree"], 30)
        for left, right in zip(self.report["rows"]["even"], self.report["rows"]["anchor"],
                               strict=True):
            self.assertEqual(left["test"], right["test"])
            self.assertEqual(left["p_ties"], 2)
            self.assertEqual(right["p_ties"], 1)
            self.assertEqual(left["test_errors"], 0 if left["agree"] else len(left["test"]))
            self.assertTrue(set(left["train"]) < set(right["train"]))


if __name__ == "__main__":
    unittest.main()
