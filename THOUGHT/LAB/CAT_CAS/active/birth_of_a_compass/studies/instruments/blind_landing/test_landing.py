"""Test observability, causality, the decision boundary and timing controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from landing_source import BLOCK, PANEL, read, rows
from detector import DISTINCT, Q, SAME, Reader, forecast, truncate
from motion import (CLOCKS, DIRECTION, FIXED, ID, NEXT, adaptive_path, available,
                    mask, matching, partition)
from stop_policy import COST, TOP, WARM, certify
from use_landing import DENOM, choose, margin, oracle


class Checks(unittest.TestCase):
    def test_relative_phase(self):
        self.assertEqual(len(set(NEXT)), 44)
        for s, v, d in CLOCKS:
            c = CLOCKS.index((s, v, d))
            # Reversing the motion gives the same underlying graph.
            reverse = tuple(NEXT[c].index(j) for j in range(22))
            self.assertEqual(ID[c], ID[NEXT.index(reverse)])
            self.assertNotEqual(ID[c], ID[CLOCKS.index((s, v, -d))])
            self.assertEqual(NEXT[c][:11], NEXT[CLOCKS.index((s, v, -d))][:11])

    def test_mask_cover(self):
        self.assertEqual(sum(mask(DIRECTION)), 22)
        self.assertEqual(len(available((0, 1, 2))[0]), 125)
        queries = {mask(matching(i, j)) for i, j in product(range(11), repeat=2)}
        self.assertEqual(len(queries), 121)
        self.assertEqual({sum(q) for q in queries}, {4})
        self.assertEqual(len(partition(FIXED)), 44)
        for j in range(15):
            self.assertLess(len(partition(FIXED[:j]+FIXED[j+1:])), 44)
        self.assertEqual(max(map(len, map(adaptive_path, range(44)))), 12)

    def test_nulls(self):
        self.assertEqual(SAME[1]+SAME[3], DISTINCT[1]+DISTINCT[3])
        self.assertGreater(SAME[3], DISTINCT[3])
        d = Reader("both")
        self.assertEqual(d.choose(), DIRECTION)
        d.accept(DIRECTION, (0, 0, BLOCK))
        self.assertEqual(len(set(forecast(d.weights))), 1)
        self.assertTrue(np.all(choose(forecast(d.weights)) == 11))
        self.assertEqual(oracle()["stationary"], 0)

    def test_support(self):
        d = Reader("one")
        for _ in range(5):
            d.accept(matching(1, 3), (0, 0, BLOCK))
        self.assertGreater(min(d.weights), 0)
        self.assertEqual(min(truncate(d.weights)), 0)
        self.assertLessEqual(sum(truncate(d.weights)), Q)

    def test_early(self):
        r = read("earliest.json")
        self.assertEqual(r["ordered_pairs"], 140625)
        self.assertLess(max(map(Fraction, r["margins"])), 0)
        self.assertGreater(Fraction(r["gain"]), 0)
        self.assertEqual(margin(3, Fraction(r["witness"])), Fraction(r["gain"]))

    def test_certificates(self):
        holds = {}
        certify(holds, [1]*44, 0, "")
        self.assertFalse(holds)
        certify(holds, [1]+[0]*43, BLOCK, "path")
        self.assertEqual(set(holds), {1, 100, 1000})
        self.assertTrue(all(r["certified"] for r in holds.values()))
        self.assertLess(oracle()["one"]*DENOM-WARM, COST)
        self.assertLess(COST, TOP)
        self.assertLess(TOP, 2*COST)

    def test_caps(self):
        r = read("scores.json")
        self.assertEqual(len(r["reports"]), 20)
        for row in r["reports"]:
            self.assertEqual(row["sums"]["paid"], PANEL*44*row["size"])
            if row["policy"] == "two":
                self.assertEqual(row["sums"]["value"], 0)
                self.assertEqual(Fraction(row["sums"]["correct"]), Fraction(PANEL*44, 22))

    def test_independent_time(self):
        results = read("stopping.json")
        for row, u in zip(read("timing.json")["cases"], results["fresh"], strict=True):
            self.assertEqual(row["actual"], u["totals"]["net"])
            self.assertEqual(row["cross"], sum(n*row["sums"][k] for k, n in row["histogram"]))
            self.assertEqual(u["totals"]["training"], BLOCK*sum(k*n for k, n in row["histogram"]))
            self.assertEqual(row["sums"][0], 0)
            self.assertEqual(row["denominator"], row["h"]*PANEL*44*DENOM)

    def test_retained_failures(self):
        reports = [r for r in rows("stops.jsonl") if r["panel"] >= PANEL]
        self.assertEqual(len(reports), PANEL*44)
        self.assertEqual(read("stopping.json")["fresh"][0]["totals"]["negative"], len(reports))
        self.assertEqual(read("stopping.json")["fresh"][1]["totals"]["negative"], 16)
