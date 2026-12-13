"""Check algebra, null cases, sensor pooling, codebook invariance and cost controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
import ast
from fractions import Fraction as F
from itertools import product
from math import ceil
import unittest

import numpy as np

from validation_source import HOME, read, rows
from audit_clock import physical_words
from guard_policy import guard
from learner_repair import Instrument, Q
from phase_code import alphabet, cycle, orbit, packet, posterior
from score_validation import G, TARIFF
from validate_law import Validation, ceilings, first, gram, group
from world_repair import lower


class TestValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Instrument(lower()[0])
        cls.c = group(cls.m)
        cls.g = gram(cls.m)

    def test_observer_inputs(self):
        for name in ("phase_code.py", "validate_law.py", "guard_policy.py"):
            tree = ast.parse((HOME/name).read_text())
            allowed = {"math", "numpy", "functools", "itertools", "types",
                       "phase_code", "validate_law", "blind_maps", "learner_repair"}
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom):
                    self.assertIn(n.module, allowed)
                if isinstance(n, ast.Import):
                    for item in n.names:
                        self.assertIn(item.name, allowed)

    def test_ratios(self):
        self.assertEqual(len(self.c.a), 507)
        self.assertTrue(np.array_equal(self.c.inc[self.c.ids], self.m.inc))

    def test_cube(self):
        from learner_repair import SCALE
        a = np.array([[10, 2, -1], [10, -2, 1]], dtype=object)
        y, v = np.array([7, -3], dtype=object), np.array([2, -5], dtype=object)
        answers = ceilings(a, y, v, 20)
        for sign, c in zip((1, -1), answers):
            corner = []
            for x in product((-1, 1), repeat=2):
                value = F(int((a @ [1, *x]) @ y), 20)
                target = 2*Q*SCALE*(v @ x)
                corner.append(sign*(value-target))
            self.assertEqual(c, ceil(max(corner)))

    def test_degenerate(self):
        v = Validation(self.c, self.g, [0]*11)
        self.assertFalse(v.factors)
        raw = np.zeros((2048, 11, 12), dtype=np.uint8)
        result = v.evaluate(raw, np.zeros(11, dtype=int), 32)
        self.assertFalse(any(result["stops"]))
        self.assertFalse(any(t["partial"] or t["sample"] for t in result["epochs"]))

    def test_aligned_wagers(self):
        v = Validation(self.c, self.g, [Q, -Q]*5+[0])
        for i in range(len(self.c.a)):
            nums = [v.factors[x][i] for x in (1, 2, 4, 8)]
            self.assertEqual(sorted(nums, reverse=True), nums)
            self.assertTrue(4*v.r <= min(nums) and max(nums) <= 12*v.r)

    def test_threshold_boundary(self):
        for value in (19, 20, 21):
            # First product on either side of the boundary and exactly on it.
            self.assertEqual(first([100, 100*value], [0]*31+[1], 100),
                             32 if value >= 20 else 0)
        self.assertEqual(first([11], [0]*64, 10, unit=1), 32)
        self.assertEqual(first([9], [0]*64, 10, unit=1), 0)

    def test_signed_change_of_coordinates(self):
        g = cycle(G)
        rng = np.random.default_rng(81142)
        for _ in range(10):
            t = rng.permutation(np.eye(11, dtype=int))*rng.choice([-1, 1], size=11)
            f = cycle(t.T @ G @ t)
            self.assertTrue(np.array_equal(f.T @ t.T @ G @ t @ f, g.T @ G @ g))
            w = np.arange(11)
            self.assertIn(tuple(f.T @ t.T @ w), orbit(tuple(g.T @ w)))

    def test_bad_geometry(self):
        with self.assertRaisesRegex(ValueError, "two neighbors"):
            cycle(np.eye(11, dtype=int))
        g = G.copy()
        g[0, 2] = g[2, 0] = -g[0, 2]
        with self.assertRaisesRegex(ValueError, "Inconsistent signs"):
            cycle(g)

    def test_distinct_shapes(self):
        table, ids = alphabet()
        self.assertEqual((len(table), len(set(ids))), (2772, 71))
        self.assertEqual(len(set(map(tuple, table))), len(table))
        for i in range(71):
            q = table[ids == i]
            self.assertEqual(orbit(tuple(q[0])), set(map(tuple, q)))
            self.assertFalse(q.sum(axis=0).any())

    def test_private_reconstruction(self):
        table, indices = physical_words()
        labels = dict(zip(map(tuple, alphabet()[0]), alphabet()[1]))
        for w, i in zip(table, indices):
            self.assertEqual(labels[tuple(w[np.arange(11)*2 % 11])], i)

    def test_zero_evidence(self):
        zeros = np.zeros(len(alphabet()[0]))
        for code in range(71):
            self.assertFalse(any(posterior(zeros, cycle(G), code)))
            self.assertFalse(any(posterior(zeros, cycle(G), code, True)))

    def test_dominant_likelihood(self):
        table, ids = alphabet()
        logs = np.full(len(table), -1500.0)
        logs[17] = 0.0
        self.assertEqual(packet(logs), ids[17])
        self.assertEqual(posterior(logs, np.eye(11), int(ids[17])), (Q*table[17]).tolist())

    def test_budgets(self):
        for k, info in read("teams.json")["scores"].items():
            n = int(k)
            self.assertEqual(info["sensor_bits"], (288+32*(n-1))*132)
            self.assertEqual(info["sensor_bits"], (32+256//n)*n*132)
            self.assertEqual(info["initial_setup"], n*TARIFF)
            self.assertLess(info["unicast_bits"], info["extra_control_bits"])

    def test_paid_restoration(self):
        fleet = rows("fleet.jsonl")
        self.assertEqual(len(fleet), 32)
        for item in fleet:
            self.assertEqual(len(item["payments"]), 56)
            for rec in item["payments"]:
                self.assertEqual(rec["tape"]["before"], rec["tape"]["after"])

    def test_harm_is_counted(self):
        info = read("teams.json")["scores"]["32"]["arms"]
        self.assertGreater(info["shared"]["hurt"], info["equal"]["hurt"])
        self.assertLess(info["stale"]["recovered"], info["alone"]["recovered"])

    def test_shrink(self):
        g = np.eye(2, dtype=np.int64)
        _, t = guard(np.log([0.8, 0.2]), g, np.arange(2), g)
        self.assertEqual(t, 4)

    def test_opposing_directions(self):
        u = np.array([[1], [-1]])
        g = np.ones((1, 1), dtype=np.int64)
        for probability, best in ((0.5, 0), (0.9, 0), (0.99, 8)):
            _, t = guard(np.log([probability, 1-probability]), u, np.arange(2), g)
            self.assertEqual(t, best)

    def test_same_message_no_alignment(self):
        a, ids = alphabet()
        for k in (0, 7, 70):
            w, t = guard(np.zeros(len(a)), a, ids, G, k)
            self.assertEqual((w, t), ([0]*11, 0))

    def test_separate_trials(self):
        from freeze_teams import EVENTS
        from freeze_guard import FRESH
        self.assertFalse(set(EVENTS) & set(FRESH))
        self.assertEqual((len(EVENTS), len(FRESH)), (256, 256))


if __name__ == "__main__":
    unittest.main()
