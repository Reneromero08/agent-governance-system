"""Independent arithmetic, access and accounting checks for coherent substitution.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_coherence.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect coherent false equations with controlled observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a detection decision for calibration
"""
from collections import defaultdict
from itertools import combinations
import json
from math import gcd, prod
from random import Random
import unittest

import experiment as e
import followup
import probe
import stress


class Coherence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((e.HERE/"results.json").read_bytes())
        cls.rows = {tuple(row[:3]): dict(zip(cls.report["columns"], row, strict=True))
                    for row in cls.report["rows"]}

    def test_concrete(self):
        x, y = (17, 63, 80), (17, 5103, 5120)
        self.assertEqual(probe.directed(y, 11), 2)
        q = ("shear", 11, 2)
        self.assertTrue(e.read(q, y, y))
        self.assertFalse(e.read(q, x, y))
        self.assertEqual(5103+2*17, 467*11)
        self.assertEqual(63+2*17, 97)

    def test_all_actions_small(self):
        # Enumerate unstructured equal-radical pairs without the power generator.
        groups = defaultdict(list)
        P = [p for p in range(2, 257) if all(p%t for t in range(2, p))]
        for c in range(2, 257):
            for a in range(1, c//2+1):
                if gcd(a, c) == 1:
                    row = (a, c-a, c)
                    groups[tuple(gcd(n, prod(P)) for n in row)].append(row)
        n = 0
        for bucket in groups.values():
            for x, y in combinations(bucket, 2):
                n += 1
                difference = abs(x[0]*y[1]-y[0]*x[1])
                self.assertTrue(0 < difference < x[2]*y[2])
                for p in probe.PANEL:
                    mismatches = [m for m in range(p) if
                                  bool((x[1]+m*x[0])%p) != bool((y[1]+m*y[0])%p)]
                    if prod(x)%p == 0:
                        self.assertFalse(mismatches)
                    else:
                        roots = [m for m in range(p) if (y[1]+m*y[0])%p == 0]
                        self.assertEqual(roots, [probe.directed(y, p)])
                        self.assertEqual(roots[0] in mismatches, difference%p != 0)
                        self.assertEqual(len(mismatches), 0 if difference%p == 0 else 2)
        self.assertGreater(n, 0)

    def test_true_closed_counterparts(self):
        for j in range(2*len(e.world.TWINS)):
            bad = e.world.episode("shared", 0, True, j, True, 0, 0)
            good = e.world.episode("shared", 0, True, j^1, False, 0, 0)
            self.assertNotEqual(bad.truth, good.truth)
            self.assertEqual((bad.public, bad.rest, bad.premium),
                             (good.public, good.rest, good.premium))
            y = e.trust.screen(bad.public)
            self.assertEqual(y, good.truth)
            for p in probe.PANEL:
                for m in range(p):
                    q = ("shear", p, m)
                    self.assertEqual(e.read(q, y, bad.premium), e.read(q, good.truth, good.premium))

    def test_price_and_counterfactuals(self):
        self.assertEqual(self.report["sources"], e.pinned())
        self.assertEqual(len(self.rows), len(e.MODES)*len(probe.NAMES)*len(e.LIMITS))
        for (mode, name, limit), r in self.rows.items():
            self.assertEqual(r["false_alarm"], 0)
            self.assertEqual(r["detected"]+r["wrong"], 3200)
            self.assertEqual(r["accepted"], r["correct"]+r["wrong"])
            self.assertEqual(r["correct"], 28800)
            self.assertLessEqual(r["questions"], limit*32000)
            self.assertEqual(r["extra_credits"], 4*r["questions"])
            self.assertEqual(r["actions"], r["questions"] if name in
                             ("Occupied", "Random", "Directed") else 0)
            active, reference = e.MODES[mode]
            if name in ("Repeat", "Occupied") or not limit or not (
                    reference if name in ("Bracket", "Level") else active):
                self.assertEqual(r["detected"], 0)
            if reference and name == "Bracket" and limit >= 2:
                self.assertEqual(r["detected"], 3200)
            if active and name == "Directed" and limit >= 4:
                self.assertEqual(r["detected"], 3200)
        for i, method in enumerate(("Directed", "Random"), 1):
            counts = self.report["primary"]["per_seed_directed_random"]
            self.assertEqual(sum(t[i] for t in counts),
                             self.rows["actuator", method, 1]["detected"])

    def test_all_orders_and_trap(self):
        geometry = self.report["geometry"]
        self.assertEqual(sum(len(geometry[k]) for k in ("new", "oversize", "repeated")), 56)
        for row in geometry["new"]+geometry["known"]:
            self.assertGreaterEqual(len(row["fresh"]), 3)
            for subset in combinations(row["fresh"], 3):
                self.assertTrue(set(subset).intersection(row["separates"]))
        trap = followup.exception()
        self.assertTrue(set(trap["fresh"][:4]).isdisjoint(trap["separates"]))
        self.assertEqual(trap["prob_miss_four"], "5/126")

    def test_stop_at_first_contradiction(self):
        y = (17, 5103, 5120)
        checks = probe.plans(y, ((2, 2, 10),), 2, Random(11))[-1]
        self.assertEqual(probe.inspect(checks, 0, lambda _: self.fail()), (False, 0))
        answers = {checks[0][0]: False}
        self.assertEqual(probe.inspect(checks, 16, answers.pop), (True, 1))
        self.assertFalse(answers)
        self.assertEqual(stress.trap()["first_separating_prime"], 23)


if __name__ == "__main__":
    unittest.main()
