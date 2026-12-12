"""Cross-check first passage, panel independence, channel corruption and exact counts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_stopping
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 stopping under noisy evidence and Q34 agreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from math import comb
import unittest

import numpy as np

from run import RECORDS, RESULT, SEEDS
from exact_paths import independent, permutations, terminals
from reversal import invert
from stopping import BUDGETS, LIMIT, Decision, boundary, sequential, significant
from trials import channels, build, monitor, panel, plan, split


class StoppingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(RESULT.read_bytes())
        cls.rows = [json.loads(line) for line in RECORDS.read_bytes().splitlines()]

    def test_never_reads_future(self):
        def limited(seq):
            yield from seq
            self.fail("Read an unused suffix")

        self.assertEqual(sequential(limited([1]*14)), Decision(0, 14, "answer"))
        self.assertEqual(sequential(limited([0]*14)), Decision(1, 14, "answer"))
        self.assertEqual(sequential(limited([1, 0]*17)), Decision(None, 34, "weak"))
        self.assertEqual(sequential(limited([0]*13), 13), Decision(None, 13, "cap"))
        self.assertEqual(sequential(limited([1]*14), 14), Decision(0, 14, "answer"))
        self.assertIsNone(monitor((), None))

    def test_thresholds_by_rational_likelihood(self):
        for n in range(1, LIMIT+1):
            for k in range(n+1):
                a = Fraction(3, 2)**k * Fraction(1, 2)**(n-k)
                b = Fraction(3, 2)**(n-k) * Fraction(1, 2)**k
                expected = "answer" if max(a, b) >= 200 else (
                    "weak" if max(a, b) <= Fraction(1, 100) else "cap" if n == LIMIT else None)
                result = boundary(n, k)
                self.assertEqual(result.reason if result else None, expected)
                if expected == "answer":
                    self.assertEqual(result.answer, int(b > a))

    def test_fixed_tests(self):
        for n in BUDGETS:
            hits = sum(comb(n, k) for k in range(n+1) if significant(n, k))
            self.assertLessEqual(100*hits, 2**n)
        self.assertFalse(significant(4, 4))
        self.assertTrue(significant(8, 8))
        self.assertTrue(significant(8, 0))

    def test_brute_force_by_histogram(self):
        cap = 16
        iid, shuffled = terminals(cap)
        answers, early, weighted = Counter(), Counter(), Counter()
        for labels in product((0, 1), repeat=cap):
            votes = tuple(int(v == (i+1) % 2) for i, v in enumerate(labels))
            d = sequential(votes, cap)
            event = ("first", "second")[d.answer] if d.answer is not None else d.reason
            answers[sum(labels), d.spent, event] += 1
            early[d.spent, event] += 1
            weighted[d.spent, event] += 3**sum(votes)
        for total in range(cap+1):
            _, t, den = permutations(shuffled, total, cap)
            self.assertEqual(den, comb(cap, total))
            self.assertEqual(t, Counter({(n, e): c for (s, n, e), c in answers.items() if s == total}))
        self.assertEqual(independent(iid, Fraction(1, 2), cap)[1], early)
        self.assertEqual(independent(iid, Fraction(3, 4), cap)[1], weighted)

    def test_independent_shuffle_recursion(self):
        # Draw labels without replacement. Compare to suffix counting at
        # the maximizer and at both extreme label histograms.
        for total in (0, 64, 128):
            live = {(0, total): 1.}
            answered = 0.
            for i in range(LIMIT):
                nxt = Counter()
                for (k, left), prob in live.items():
                    for label, ways in ((1, left), (0, LIMIT-i-left)):
                        if ways == 0:
                            continue
                        p = prob * ways / (LIMIT-i)
                        wins = k + (label == (i+1) % 2)
                        stop = boundary(i+1, wins)
                        if stop is None:
                            nxt[wins, left-label] += p
                        elif stop.answer is not None:
                            answered += p
                live = nxt
            self.assertAlmostEqual(answered, self.report["exact"]["by_histogram"][total]["answer"],
                                   places=13)
        self.assertLess(Fraction(self.report["exact"]["worst_fraction"]), Fraction(1, 100))

    def test_panel_and_corruption(self):
        for seed in SEEDS[::64]:
            w = build(seed)
            train, offers, test, _ = split(w)
            self.assertEqual(sorted([*train, *offers.ravel(), *test]), list(range(16)))
            base, preview, d = plan(w, train, offers)
            i = d["request"]
            self.assertIsNotNone(monitor(base.winners(), preview[i]))
            raw, y = panel(w, offers[i], i)
            for j in (0, 1):
                self.assertTrue(np.isin(raw[j::2], w.a[offers[i, j]]).all())
            feeds = channels(y, seed)
            self.assertEqual(sorted(map(tuple, y)), sorted(map(tuple, feeds["shuffle"])))
            np.testing.assert_array_equal(feeds["inverted"][::2], y[1::2])
            np.testing.assert_array_equal(feeds["inverted"][1::2], y[::2])
            self.assertTrue((np.abs((feeds["weak"]*y).sum(axis=1)) == 4).all())

    def test_saved_votes_and_cut(self):
        self.assertEqual([r["seed"] for r in self.rows], list(SEEDS))
        for r in self.rows:
            self.assertTrue(r["aligned"])
            for feed in r["channels"].values():
                packed = int(feed[0], 16)
                stop = Decision(*feed[1])
                prefix = [(packed >> i) & 1 for i in range(stop.spent)]
                self.assertEqual(sequential(prefix), stop)
                self.assertEqual(sequential(prefix + [0]*(LIMIT-len(prefix))), stop)
                self.assertEqual(sequential(prefix + [1]*(LIMIT-len(prefix))), stop)

    def test_partner_is_admissible(self):
        for x, y in product(range(16), repeat=2):
            self.assertEqual(invert(invert(x)), x)
            self.assertEqual(invert(x ^ y), invert(x) ^ invert(y))
            self.assertEqual(invert(x) == x, x.bit_count() % 2 == 0)
            self.assertEqual(invert(x ^ 15), invert(x) ^ 15)

    def test_registered_predictions(self):
        s = self.report["summary"]
        n = self.report["n"]
        clean, shuffle = s["clean"]["sequential"], s["shuffle"]["sequential"]
        self.assertGreaterEqual(clean["correct"]/n, .98)
        self.assertLessEqual(clean["error"], .01)
        self.assertLess(clean["mean"], 32)
        self.assertLess(clean["wrong"], s["clean"]["unique"]["wrong"])
        self.assertLessEqual(shuffle["coverage"], .02)
        self.assertGreaterEqual(shuffle["early"]/n, .85)
        self.assertGreaterEqual(s["inverted"]["sequential"]["error"], .95)
        for policies in s.values():
            for r in policies.values():
                self.assertEqual(r["correct"]+r["wrong"], r["answered"])
                self.assertEqual(r["answered"]+r["early"]+r["setup"]+r["cap"]+r["fixed_abstain"], n)


if __name__ == "__main__":
    unittest.main()
