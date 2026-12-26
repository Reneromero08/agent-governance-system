"""Check arbitrary conjunctions, blind splits, balanced alternatives, costs and forecast counts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_growth
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 growing a coordinate language from witnessed contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from collections import Counter
from math import comb
from statistics import median
import json
import unittest

import numpy as np

from census import COLS, EXTRA, TERMS, coefficients, evaluate, minimum, restrict
from grow import (JOURNAL, ORIGINAL_LOG, RECORDS, RESULT, STABLE, TWIN_LOG, digest, run,
                  sources)
from language import (POINTS, balanced, grow, observe, patch, possible, region,
                      separate, solve)


def error_count_options(row, arm):
    """Post-run sensitivity. An extra oracle reveals four flips of each old sign."""
    chart = row["native" if arm == "native" else "scrambled"]
    original = int(row["old"], 16)
    available, needed = [32, 32], [4, 4]
    for z, count in row["arms"][arm]["main"]["queries"][:48]:
        sign = original >> chart[z] & 1
        available[sign] -= 1
        needed[sign] -= int(count >= 144)
    return comb(available[0], needed[0])*comb(available[1], needed[1])


class GrowthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(map(json.loads, RECORDS.read_bytes().splitlines()))
        cls.data = json.loads(RESULT.read_bytes())
        cls.census = json.loads(EXTRA.read_bytes())

    def test_pins_and_profiles(self):
        self.assertEqual(digest(TWIN_LOG), JOURNAL)
        self.assertEqual(digest(RECORDS), self.data["records_sha256"])
        self.assertEqual(sources(), self.data["sha256"])
        self.assertEqual(len(self.rows), 96)
        for row in self.rows:
            for arm in STABLE:
                a = row["arms"][arm]
                chart = row["native"] if arm == "native" else row["scrambled"]
                difference = int(a["truth"], 16) ^ int(row["old"], 16)
                actual = coefficients(restrict(difference, chart))
                self.assertEqual(a["main"]["full"]["poly"], actual)
                self.assertEqual(a["balance"]["poly"], actual)
                self.assertEqual(a["main"]["widest"], actual)
                if arm in ("native", "scrambled", "fresh"):
                    self.assertEqual(difference.bit_count(), 8)
                    self.assertEqual((difference & int(row["old"], 16)).bit_count(), 4)

    def test_shortest_witness_on_every_four_bit_subset(self):
        # Check all witnesses contained in a small coordinate face.
        for w in range(1, 1 << 16):
            m, _ = separate(w)
            self.assertEqual(m, next(t for t in TERMS if (w & COLS[t]).bit_count() % 2))
        with self.assertRaises(ValueError):
            separate(0)

    def test_unregistered_sixth_order_and_every_monomial(self):
        # Deliberately remove sign balance. No instruction caps growth at five.
        for m in POINTS:
            samples = [(z, int(z & m == m)) for z in POINTS]
            found = grow(samples)
            self.assertEqual(found["poly"], [m])
            self.assertEqual(found["order"], m.bit_count())
            self.assertEqual(bool(found["added"]), m.bit_count() > 2)
        sixth = [(x, int(x == 63)) for x in POINTS]
        self.assertEqual(solve(sixth, TERMS[:-1]), (None, (1 << 64)-1))

    def test_face_dimension(self):
        # Every possible selected face has the same restriction nullity.
        for i in range(5):
            for h in range(2):
                visible = sum(1 << x for x in POINTS if x < 32 or x >> i & 1 == h)
                for degree in range(6):
                    mask = next(t for t in TERMS if t.bit_count() == degree and not t & 32)
                    self.assertEqual(minimum(visible, COLS[mask]), (degree, possible(degree)))
        self.assertEqual(region([0]*32), tuple(range(32, 64, 2)))

    def test_frozen_prefix_and_no_balance_leak(self):
        # Two balanced worlds agree everywhere except two withheld packets.
        # For either world, the mock successor yields exact old mismatch labels.
        old = sum(1 << x for x in range(256) if x & 2)
        chart = list(POINTS)
        def fit(mask):
            spent = []
            def buy(indices):
                spent.extend(indices)
                return np.array([[64 + 2*((x >> 1 & 1) ^ (mask >> x & 1))]*256
                                 for x in indices], dtype=np.uint8)
            log = observe(old, chart, buy)
            self.assertEqual(len(set(spent)), 64)
            return log
        a, b = fit(0), fit((1 << 33) | (1 << 35))
        self.assertEqual(a["early"], b["early"])
        self.assertNotEqual(a["full"], b["full"])
        self.assertEqual(a["queries"][:48], b["queries"][:48])
        self.assertEqual(patch(old, chart, b["full"]["poly"]), old ^ (1 << 33) ^ (1 << 35))

    def test_holds_and_invalid_readings(self):
        def flat(xs):
            return np.tile(np.array([64, 65]*128, dtype=np.uint8), (len(xs), 1))
        for policy in (observe, balanced):
            log = policy(1 << 65, POINTS, flat)
            self.assertEqual(set(log), {"queries"})
            self.assertEqual(len(log["queries"]), 32)
            with self.assertRaises(ValueError):
                policy(0, POINTS, lambda xs: np.zeros((len(xs), 256), np.uint8))

    def test_saved_calls_and_no_overcharge(self):
        n, changed = 0, 0
        for row in self.rows:
            for arm in STABLE:
                panel = row["arms"][arm]
                quick = panel["balance"]
                asked = {x for x, _ in quick["queries"]}
                self.assertTrue(quick["inferred"])
                self.assertEqual(set(quick["inferred"]), set(POINTS)-asked)
                n += len(quick["inferred"])
                rule = evaluate(quick["poly"])
                changed += sum(rule >> z & 1 for z in quick["inferred"])
        self.assertEqual((n, changed), (4002, 94))
        self.assertEqual(self.data["results"]["stable"]["balance"]["fit_samples"], (672*64-n)*256)

    def test_forecasts_and_hold(self):
        held, total = [], Counter()
        for row in self.rows:
            self.assertFalse(row["arms"]["sealed"]["scores"])
            for arm in STABLE:
                score = row["arms"][arm]["scores"]["full"]
                if not score["passed"]:
                    self.assertNotIn("transfer", score)
                    held.append((row["index"], arm, score["worst"]))
                else:
                    self.assertEqual(score["transfer"]["choice"], row["task"])
                    total.update(score["forecast"])
                    total["devices"] += 1
        self.assertEqual(held, [(67, "quadratic", 71)])
        self.assertEqual(total, self.data["prediction"]["stable"]["all"])

    def test_prior_sensitivity(self):
        for arm, unique, middle in (("native", 96, 1), ("scrambled", 17, 28), ("fresh", 12, 28)):
            sizes = [error_count_options(r, arm) for r in self.rows]
            self.assertEqual((sizes.count(1), median(sizes)), (unique, middle))

    def test_example_and_restoration(self):
        a, b = [json.loads(p.read_bytes().splitlines()[0]) for p in (TWIN_LOG, ORIGINAL_LOG)]
        row, receipt = run(a, b)
        self.assertEqual(json.loads(json.dumps(row)), self.rows[0])
        for before, after in (("pre", "post"), ("before", "after")):
            self.assertEqual(receipt[before], receipt[after])
        self.assertEqual(receipt["phase"]["pre"], receipt["phase"]["post"])
        x = self.census["example"]
        self.assertEqual(x["completions"], 12870)
        self.assertEqual(x["ones_per_position"], [6435]*16)
        self.assertEqual(x["chart_packets"], [69, 65])


if __name__ == "__main__":
    unittest.main()
