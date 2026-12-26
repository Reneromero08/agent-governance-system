"""Offline checks independent of access to the large external catalogue.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_resolution.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test selective refinement of local measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact arithmetic on a known prime panel
OFF-FRAME: resolves a value for calibration
"""
from itertools import combinations
import json
from math import gcd, prod
import random
import unittest

import policy
from run import HERE, P, SEED, gamma, observe


class Tests(unittest.TestCase):
    def test_small(self):
        """All primitive sums through c=128, at four public caps."""
        panel = tuple(p for p in range(2, 129) if all(p % j for j in range(2, p)))
        rng = random.Random(SEED)
        for c in range(2, 129):
            for a in range(1, c//2+1):
                b = c-a
                if gcd(a, b) != 1:
                    continue
                row = (a, b, c)
                for k in range(1, 5):
                    base, slots, exact = observe(row, panel, k)
                    cap = prod(panel)**k
                    self.assertEqual(base, tuple(gcd(n, cap) for n in row))
                    expected = tuple(tuple(p for p in panel if n % p**k == 0) for n in row)
                    self.assertEqual(slots, expected)
                    for p, e in exact.items():
                        self.assertTrue(prod(row) % p**e == 0 and prod(row) % p**(e+1) != 0)
                    optimum = min(len(x)+len(y) for x, y in combinations(slots, 2))
                    plans = policy.plans(slots, rng)
                    self.assertEqual(len(plans[0]), optimum)
                    for name, plan in zip(policy.NAMES, plans, strict=True):
                        paid = {p: exact[p] for p, _ in plan}
                        result, alarm = policy.decode(base, slots, k, plan, paid.pop)
                        self.assertFalse(paid or alarm)
                        unknown = sum(any(p != 2 for p in s) for s in slots)
                        abstain = name == "only_two" and unknown > 1
                        self.assertEqual(result, None if abstain else row)
                        if name == "only_two":
                            self.assertTrue(all(p == 2 for p, _ in plan))

    def test_public_twins(self):
        """A single mixed vector can be one error from either valid sum."""
        x = (17, 63, 80)
        y = (17, 5103, 5120)
        base, slots, left = observe(x, P, 2)
        self.assertEqual(observe(y, P, 2), (base, slots, {2: 10, 3: 6}))
        self.assertEqual(left, {2: 4, 3: 2})
        plan = policy.selective(slots)
        self.assertEqual(plan, ((2, 2),))
        mixed = {2: 10, 3: 2}
        self.assertEqual(policy.decode(base, slots, 2, plan, mixed.get), (y, False))
        self.assertEqual(policy.decode(base, slots, 2, plan, mixed.get, left.get), (None, True))
        self.assertEqual(policy.decode(base, slots, 2, ((2, 2), (3, 1)), mixed.get), (None, True))
        self.assertEqual(policy.decode(base, slots, 2, ((3, 1),), mixed.get), (x, False))

    def test_bit_accounting(self):
        self.assertEqual([gamma(i) for i in range(1, 10)], [1, 3, 3, 5, 5, 5, 5, 7, 7])
        with self.assertRaises(ValueError):
            gamma(0)
        data = json.loads((HERE/"results.json").read_bytes())
        n = data["nested"][-1]["rows"]
        for name, record in data["policies"].items():
            hist = record["request_histogram"]
            self.assertEqual(sum(hist.values()), n)
            self.assertEqual(sum(int(q)*m for q, m in hist.items()), record["requests"])
            self.assertEqual(record["recovered"]+record["abstained"], n)
            self.assertGreaterEqual(record["reply_bits"], record["requests"])
            if name != "only_two":
                self.assertEqual(record["recovered"], n)
        for i, name in enumerate(("uniform", "selective")):
            total = sum(t[i]*t[2] for t in data["saturated_and_bought"])
            self.assertEqual(data["policies"][name]["requests"], total)
        self.assertTrue(all(3*q <= 2*r for r, q, _ in data["saturated_and_bought"]))

    def test_fault_controls(self):
        data = json.loads((HERE/"faults.json").read_bytes())
        sample = data["bank"]["by_cause"]["sampling"]
        self.assertEqual(sample["false_structural"], 190)
        self.assertEqual(sample["solved_but_wrong_cause"], 190)
        self.assertEqual(sample["healthy_ordinary_separates"], 384)
        self.assertEqual(data["bank"]["by_cause"]["structural"]["healthy_ordinary_separates"], 0)
        t = data["primes"]["substitutions"]
        n = len(data["primes"]["twins"])*2
        self.assertEqual(t["honest"]["correct"], n)
        self.assertEqual(t["independent"]["alarm"], n)
        self.assertEqual(t["full"]["at_least_two_repairs"], n)
        for channel in ("shared", "lone"):
            self.assertEqual(t[channel]["accepted_twin"], n)
            self.assertEqual(t[channel]["alarm"], 0)


if __name__ == "__main__":
    unittest.main()
