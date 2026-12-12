"""Reproduce the one-bit pilot and check cost, exposure and blind replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_trust.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 budget independent checks under hidden faults
BRANCH_STATUS: OPEN
OFF_MOONSHOT: ordered sums and simulated sensor costs
OFF-FRAME: resolves a value for calibration
"""
from collections import Counter
import json
from math import gcd
import unittest

import trust
import world as w
import experiment


def pilot(row, observed, slots, cap):
    """Given all ordinary answers, only the threshold callback uses the true row."""
    options = trust.candidates(tuple(observed), slots, cap)
    if len(options) == 1:
        answer = options[0]
    else:
        (p, h), choices = trust.question(options, slots[2])
        if h <= cap:
            raise ValueError("Threshold was already public")
        answer = choices[row[2] % p**h == 0]
    if answer != tuple(row):
        raise ValueError("Wrong correction")
    return len(options)-1


class Check(unittest.TestCase):
    def test_twin_pilot(self):
        twins = json.loads((w.PREVIOUS/"faults.json").read_bytes())["primes"]["twins"]
        n = bits = 0
        for item in twins:
            [p] = item["bought_differences"]
            j = next(i for i, ps in enumerate(item["slots"]) if p in ps)
            for d in (0, 1):
                x, y = item["rows"][d], item["rows"][1-d]
                z = x.copy()
                z[j] = x[j]//p**trust.valuation(x[j], p)*p**trust.valuation(y[j], p)
                bits += pilot(x, z, item["slots"], item["cap"])
                n += 1
        self.assertEqual((n, bits), (24, 24))

    def test_eight_pairs(self):
        pairs = json.loads((w.PREVIOUS/"results.json").read_bytes())["cap_two_pairs"]
        panel = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
        n = bits = 0
        for item in pairs:
            for d in (0, 1):
                x, y = item["rows"][d], item["rows"][1-d]
                z = x.copy()
                slots = [[p for p in panel if t%(p*p) == 0] for t in x]
                j = next(i for i, ps in enumerate(slots) if 2 in ps)
                z[j] = x[j]//(x[j] & -x[j])*(y[j] & -y[j])
                bits += pilot(x, z, slots, 2)
                n += 1
        self.assertEqual((n, bits), (16, 4))

    def test_small_faults(self):
        primes = [p for p in range(2, 129) if all(p%i for i in range(2, p))]
        n = bits = 0
        for c in range(2, 129):
            for a in range(1, c//2+1):
                if gcd(a, c) != 1:
                    continue
                x = (a, c-a, c)
                for k in range(1, 5):
                    slots = [[p for p in primes if t%p**k == 0] for t in x]
                    for i, ps in enumerate(slots):
                        for p in ps:
                            vals = [x[i]*p]
                            if x[i]%p**(k+1) == 0:
                                vals.append(x[i]//p)
                            for value in vals:
                                z = list(x)
                                z[i] = value
                                bits += pilot(x, z, slots, k)
                                n += 1
        self.assertEqual((n, bits), (18828, 6))

    def test_guard_and_panel(self):
        for twin, n in [(False, len(w.ORDINARY)), (True, 2*len(w.TWINS))]:
            for code in range(n):
                x, _, base, slots, _, plan, _ = w.source(twin, code)
                case = w.episode("ordinary", 0, twin, code, False, 0, 0)
                self.assertEqual(trust.screen(case.public), x)
                self.assertEqual(case.public.base, base)
                self.assertEqual(sum(map(len, slots))-max(map(len, slots)), len(plan))
                self.assertEqual(len(plan)+len(case.rest), sum(map(len, slots)))
                for i, ps in enumerate(slots):
                    ratio, remainder = divmod(x[i], base[i])
                    self.assertEqual(remainder, 0)
                    for p in ps:
                        self.assertEqual(trust.valuation(base[i], p), 2)
                        while ratio % p == 0:
                            ratio //= p
                    self.assertEqual(ratio, 1)

    def test_matched_control(self):
        # The entire purchased ordinary transcript is identical, even at full depth.
        left, right = (list(w.stream(s, w.SEEDS[0], w.tape_state()))
                       for s in ("coherent", "shared"))
        for block, copied in zip(left, right, strict=True):
            self.assertEqual(len(block), 100)
            for a, b in zip(block, copied, strict=True):
                self.assertEqual(a.public, b.public)
                self.assertEqual(a.rest, b.rest)
                self.assertEqual(a.truth, b.truth)
                self.assertEqual(a.premium != b.premium, a.fault)
                self.assertEqual(trust.screen(a.public) != a.truth, a.fault)

    def test_blind_switch(self):
        blocks = list(w.stream("moving", w.SEEDS[0], w.tape_state()))
        banks = []
        for block in blocks:
            self.assertEqual(Counter(c.public.bank for c in block), {i: 25 for i in range(4)})
            self.assertEqual(sum(c.fault for c in block), 10)
            self.assertEqual(sum(c.twin for c in block), 50)
            [hot] = {c.public.bank for c in block if c.fault}
            banks.append(hot)
            for c in block:
                if c.twin and c.fault:
                    self.assertIsNotNone(trust.screen(c.public))
                    self.assertNotEqual(c.truth, trust.screen(c.public))
        self.assertEqual(len(set(banks[:10])), 1)
        self.assertEqual(len(set(banks[10:])), 1)
        self.assertNotEqual(banks[9], banks[10])

    def test_charging(self):
        block = next(w.stream("uniform0", w.SEEDS[0], w.tape_state()))
        ask, _ = w.instrument(block, 0)
        with self.assertRaises(ValueError):
            ask((0,))
        ask, _ = w.instrument(block, 20)
        ask((0,))
        with self.assertRaises(ValueError):
            ask((0,))
        with self.assertRaises(ValueError):
            ask((1, 4, 1))

    def test_affordable_exploration(self):
        block = next(w.stream("uniform0", w.SEEDS[0], w.tape_state()))
        views = tuple(c.public for c in block)
        for budget in range(5, 31):
            ask, _ = w.instrument(block, budget)
            _, _, counts = trust.decide("Compass", views, budget, 53, (), ask)
            self.assertGreaterEqual(counts["audits"], 1)
            self.assertEqual(counts["explored"], (counts["audits"]+4)//5)

    def test_report(self):
        data = json.loads((w.HERE/"results.json").read_bytes())
        self.assertEqual(data["sources"], w.sources())
        table = {}
        for values in data["rows"]:
            row = dict(zip(data["columns"], values, strict=True))
            sc, price, name = values[:3]
            self.assertEqual(row["n"], 100*w.BLOCKS*len(w.SEEDS))
            self.assertEqual(row["correct"]+row["wrong"]+row["abstain"], row["n"])
            self.assertLessEqual(row["extra"], price*w.BLOCKS*len(w.SEEDS))
            self.assertGreaterEqual(row["extra"], 4*row["bits"])
            self.assertLessEqual(row["wrong"], row["faults"])
            if sc not in ("shared", "coherent") and name == "Certify":
                self.assertEqual(row["wrong"], 0)
            table[sc, price, name] = row
        self.assertEqual(len(table), len(w.SCENARIOS)*len(w.BUDGETS)*len(trust.NAMES))
        controls = json.loads((w.HERE/"controls.json").read_bytes())["controls"]
        for sc in ("moving", "silent"):
            for key in ("wrong", "abstain", "extra", "bits"):
                self.assertEqual(controls[sc]["no_memory"][key], table[sc, 100, "Random"][key])
        for name in experiment.COMPARATORS:
            results = data["primary"]["paired"][name]
            self.assertEqual(sum(results["fewer_wrong_by_seed"]),
                             table["moving", 100, name]["wrong"]-table["moving", 100, "Compass"]["wrong"])


if __name__ == "__main__":
    unittest.main()
