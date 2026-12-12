"""Check fairness, sequential scores, the holdout, clock controls and the order census.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_fresh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning causal contact without exact event replay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from fractions import Fraction
from itertools import product
import json
import unittest

import numpy as np

from fresh import (BUDGETS, INFORMATIVE, RECORDS, RESULT, RULES, STREAMS, THRESHOLD,
                   assess, compatible, digest, one, sources, unpack, validate)
from fresh_world import Bench, pack, response
from observer_fresh import PARITY, Decision, numerators, predict_changes
from temporal import EXTRA, multiplicity


def ratio(z):
    n = len(z)
    ones = sum(z)
    r = sum(a == b for a, b in zip(z, z[1:]))
    level, memory = numerators(n, ones, r)
    return Fraction(level+memory, 4**(n+1))


class FreshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(line) for line in RECORDS.read_bytes().splitlines()]
        cls.data = json.loads(RESULT.read_bytes())

    def test_fresh_response_and_restoration(self):
        for k, base in product(range(8), (0, 1)):
            route = [0 if k & (1 << j) else 2 for j in range(3)]
            phase = bytearray([2*base, 1, 3])
            saved = bytes(phase)
            draws = iter([0]*8)
            reads = list(response(phase, route, 0, range(8), draws))
            self.assertEqual(len(reads), 8)
            self.assertEqual(bytes(phase), saved)
            self.assertEqual(next(draws, "end"), "end")
            for h in range(8):
                z = [bit ^ PARITY[x][h] for x, bit in reads]
                self.assertEqual(sum(z), 8*base if k == h else 4)

    def test_no_reused_event_source(self):
        row, bench = one(4)
        self.assertIsInstance(bench, Bench)
        self.assertEqual(bench.events, set(range(55, 64)))
        with self.assertRaisesRegex(ValueError, "reuse"):
            bench.panel("steady", 55, [2, 3], 1)
        predictions = {name: Decision(*self.rows[4]["primary"][name]) for name in INFORMATIVE}
        log = validate(row, bench, predictions)
        self.assertEqual(log["offsets"], list(range(55, 66)))
        self.assertEqual(log["pre"], log["post"])
        self.assertEqual(row["panels"], self.rows[4]["panels"])
        self.assertEqual(json.loads(json.dumps(row["validation"])), self.rows[4]["validation"])

    def test_integer_ratios_and_fair_update(self):
        for n in range(1, 10):
            for z in product((0, 1), repeat=n):
                a = sum(z)
                b = n-a
                r = sum(x == y for x, y in zip(z, z[1:]))
                q = Fraction(7, 4)**a*Fraction(1, 4)**b
                p = Fraction(7, 4)**b*Fraction(1, 4)**a
                m = Fraction(3, 2)**r*Fraction(1, 2)**(n-1-r)
                self.assertEqual(ratio(z), (q+p+2*m)/4)
                self.assertEqual(2*ratio(z), ratio(z+(0,))+ratio(z+(1,)))

    def test_anytime_tree(self):
        for horizon in range(2, 11):
            for threshold in (2, 4, 8):
                hits = sum(any(ratio(z[:n]) >= threshold for n in range(1, horizon+1))
                           for z in product((0, 1), repeat=horizon))
                self.assertLessEqual(threshold*hits, 2**horizon)

    def test_budget_and_stopping(self):
        def forbidden():
            self.fail("Observer looked past available credit")
            yield

        self.assertEqual(assess(forbidden(), (3,))["3"]["mixture"].cost, 0)
        for r in self.rows[:24]:
            for key in ("steady", "drifting", "flat"):
                stream = unpack(r["panels"][key])
                table = assess(stream)
                for cap in BUDGETS:
                    for rule in RULES:
                        d = table[str(cap)][rule]
                        self.assertEqual(d.cost, sum(1+x.bit_count() for x, _ in stream[:d.n]))
                        self.assertLessEqual(d.cost, cap)
                        # Missing suffix would raise if the single rule looked ahead.
                        only = assess(stream[:d.n], (cap,), (rule,))[str(cap)][rule]
                        self.assertEqual(only, d)
                        self.assertEqual(len(compatible(d)), 8 if d.mask is None else 1)

    def test_full_design_and_seeds(self):
        self.assertEqual(len(self.rows), 1624)
        self.assertEqual(self.data["sha256"], sources())
        self.assertEqual(digest(RECORDS), self.data["records_sha256"])
        combinations = set()
        for i, r in enumerate(self.rows):
            self.assertEqual(r["seed"], 2410000+100*i)
            combinations.add((i % 203, r["truth"]))
            self.assertEqual(r["roles"], r["learned"])
            self.assertEqual(np.random.default_rng(r["seed"]+4).permutation(4)[r["axis"]], 0)
            self.assertTrue(all(len(r["panels"][k]) == 512 for k in STREAMS))
            d = Decision(*r["primary"]["proxy"])
            self.assertTrue({0, 5} <= set(compatible(d, allow_proxy=True)))
        self.assertEqual(len(combinations), 1624)

    def test_new_pairs_without_outcome_access(self):
        for key in INFORMATIVE:
            selected = correct = pairs = baseline = 0
            for row in self.rows:
                choice = row["primary"][key][0]
                stream, pred = row["validation"][key]
                obs = unpack(stream)
                self.assertEqual(pack(obs), stream)
                self.assertEqual(len(obs), 64)
                if choice is None:
                    self.assertIsNone(pred)
                    continue
                self.assertEqual(tuple(pred), predict_changes(choice, [x for x, _ in obs]))
                if choice:
                    selected += 1
                    for j, (a, b) in enumerate(zip(obs[::2], obs[1::2])):
                        self.assertEqual(pred[j], ((a[0] ^ b[0]) & choice).bit_count() % 2)
                        pairs += 1
                        correct += (a[1] ^ b[1]) == pred[j]
                        baseline += a[1] == b[1]
            summary = self.data["validation"][key]["nonempty"]
            self.assertEqual((selected, correct, pairs, baseline),
                             tuple(summary[k] for k in ("selected_worlds", "correct", "pairs",
                                                        "constant_correct")))
            self.assertGreaterEqual(correct/pairs, .67)

    def test_run_counts(self):
        for n in range(1, 11):
            counts = Counter((sum(seq), 1+sum(x != y for x, y in zip(seq, seq[1:])))
                             for seq in product((0, 1), repeat=n))
            for ones in range(n+1):
                for runs in range(1, n+1):
                    self.assertEqual(multiplicity(n, ones, runs), counts[ones, runs])
        diag = json.loads(EXTRA.read_bytes())["diagnostic"]
        for v in diag.values():
            self.assertEqual(v["original"]["level"], v["mean_after_permutation"]["level"])

    def test_registered_thresholds(self):
        s = self.data["summary"]
        n = self.data["worlds"]
        self.assertEqual(THRESHOLD, 800)
        self.assertGreaterEqual(s["steady"]["128"]["mixture"]["right"]/n, .85)
        self.assertGreaterEqual(s["drifting"]["128"]["mixture"]["right"]/n, .20)
        self.assertGreaterEqual(s["drifting"]["512"]["mixture"]["right"]/n, .90)
        drift = s["drifting"]["256"]
        self.assertGreaterEqual((drift["mixture"]["right"]-drift["level"]["right"])/n, .2)
        for budget in map(str, BUDGETS):
            for name in INFORMATIVE:
                self.assertLessEqual(s[name][budget]["mixture"]["wrong"]/n, .01)
            self.assertGreaterEqual(s["flat"][budget]["mixture"]["withheld"]/n, .98)
        self.assertGreaterEqual(s["clock_fixed"]["128"]["mixture"]["false_contact"]/n, .8)
        self.assertLessEqual(s["clock_random"]["128"]["mixture"]["false_contact"]/n, .02)
        self.assertGreaterEqual(s["proxy"]["128"]["mixture"]["false_contact"]/n, .85)


if __name__ == "__main__":
    unittest.main()
