"""Check isolation, stopping costs, group ambiguity, and registered predictions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_calibration
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 instrument calibration and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from fractions import Fraction
import json
import unittest

from run import CHANNELS, RECORDS, RESULT, SEEDS, evaluate, votes
from calibration import LIMIT, ROLES, ROUTES, decide, reference
from groups import census, partitions, two_stage
from orientation import orientation_table
from panels import build, prepare, split


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(RESULT.read_bytes())
        cls.rows = [json.loads(line) for line in RECORDS.read_bytes().splitlines()]

    def limited(self, seq):
        yield from seq
        self.fail("Read past the purchased prefix")

    def test_shared_cap_and_threshold_priority(self):
        for cap, got in ((14, (14, 0, 0)), (27, (14, 0, 13)), (28, (14, 0, 14))):
            streams = {r: self.limited([1]*n) for r, n in zip(ROLES, got, strict=True)}
            o = decide("familiar", streams, limit=cap)
            self.assertEqual(o.cost, got)
            self.assertEqual(o.answer, 0 if cap == 28 else None)

    def test_early_exit(self):
        streams = dict(F=self.limited([1]*14), D=self.limited([0]*14))
        guard = decide("guard", streams)
        self.assertEqual((guard.answer, guard.reason, guard.cost),
                         (None, "conflict", (14, 14, 0)))
        stopped = decide("new", dict(D=self.limited([1, 0]*17)))
        self.assertEqual((stopped.reason, stopped.cost), ("weak", (0, 34, 0)))

    def test_truth_table_against_streams(self):
        for row in orientation_table():
            for method, expected in row["outputs"].items():
                streams = {r: self.limited([1-b]*14)
                           for r, b in zip(ROLES, row["observed"], strict=True)}
                self.assertEqual(decide(method, streams).answer, expected)

    def test_disjoint_offers_and_references(self):
        self.assertEqual([r["seed"] for r in self.rows], list(SEEDS))
        for row in self.rows:
            f, d, q = row["layout"]["pairs"]
            self.assertTrue(set(f) <= set(row["train"]))
            self.assertEqual(sorted(row["train"]+d+q+row["test"]), list(range(16)))
            self.assertTrue(all(a ^ b == 15 for a, b in (f, d, q)))
            self.assertTrue(row["aligned"])
        for seed in SEEDS[::64]:
            w = build(seed)
            train, menu, _, _ = split(w)
            models, layout = prepare(w, train, menu)
            for i, pair in enumerate(layout["pairs"]):
                for loan in range(16):
                    found = reference(models, layout["axis"], w.a[pair, loan])
                    self.assertEqual(found, None if i == 2 else layout["signs"][i])

    def test_swaps_and_shuffles(self):
        # Reversing full targets swaps endpoints and complements the votes.
        # A shuffle conserves the histogram after removing endpoint polarity.
        for row in self.rows:
            for panels in row["streams"].values():
                base, reverse, shuffled = [list(votes(x)) for x in panels]
                self.assertEqual(reverse, [1-base[i ^ 1] for i in range(LIMIT)])
                counts = [sum(v ^ (i % 2) for i, v in enumerate(stream)) for stream in (base, shuffled)]
                self.assertEqual(counts[0], counts[1])

    def test_costs_and_frozen_winners(self):
        for name, channel in CHANNELS.items():
            for method, route in ROUTES.items():
                group = self.data["summary"][name][method]
                costs = []
                successes = 0
                for row in self.rows:
                    result = evaluate(row, channel, method)
                    self.assertLessEqual(sum(result.cost), LIMIT)
                    self.assertTrue(all(r in route or not c
                                        for r, c in zip(ROLES, result.cost, strict=True)))
                    costs.append(sum(result.cost))
                    if result.answer is not None:
                        successes += row["scores"][result.answer][0]
                self.assertEqual(sum(costs), group["observations"])
                self.assertEqual(successes, group["correct"])
                self.assertEqual(len(costs), group["correct"]+group["wrong"]+group["withheld"])

    def test_group_census(self):
        # For a fixed grouping with k blocks on n points, 2^k alternatives
        # per forecast are obtained by block reversals.
        for n in range(1, 7):
            count = sum(2**(n+len(set(g))) for g in partitions(n))
            self.assertEqual(census(n)["ambiguous"], count)
        self.assertEqual(self.data["orientation"]["families"]["unrestricted"]["diagnose"]
                         ["ambiguous"], 8)

    def test_shared_budget_distribution(self):
        self.assertEqual(two_stage(27)["withheld"], 1)
        # At 28 the only way to answer is two uninterrupted 14-vote runs.
        a = (1+Fraction(92, 100)**4)/2
        p, q = a**14, (1-a)**14
        data = two_stage(28)
        self.assertEqual(data["correct_if_shared"], float(p*p+q*q))
        self.assertEqual(data["wrong_if_shared"], float(2*p*q))
        # No stage can abstain early before 34, or answer before 14.
        self.assertEqual(data["mean"], 28)

    def test_predictions(self):
        s, n = self.data["summary"], self.data["n"]
        for name in ("0", "7"):
            self.assertGreaterEqual(s[name]["familiar"]["correct"]/n, .98)
        for name in ("0", "7", "6"):
            self.assertGreaterEqual(s[name]["new"]["correct"]/n, .98)
            self.assertLess(s[name]["new"]["mean"], 64)
            self.assertGreaterEqual(s[name]["diagnose"]["both_correct"]/n, .98)
        self.assertGreaterEqual(s["6"]["familiar"]["wrong"]/n, .95)
        self.assertGreaterEqual(s["6"]["guard"]["withheld"]/n, .98)
        self.assertGreaterEqual(s["4"]["new"]["wrong"]/n, .95)
        self.assertGreaterEqual(s["4"]["guard"]["wrong"]/n, .95)
        self.assertGreaterEqual(s["shuffle"]["new"]["withheld"]/n, .98)


if __name__ == "__main__":
    unittest.main()
