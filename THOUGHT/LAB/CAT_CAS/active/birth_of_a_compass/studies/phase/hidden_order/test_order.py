"""Check blind behavior, lag inversion, independent graph lifts and pricing boundaries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
from fractions import Fraction
from itertools import combinations
import unittest

import numpy as np

from order_source import SIZES, read, rows
from anonymous_fit import (Moments, PAIRS, components, edge_ids, fit, from_three,
                           from_two, scores, split)
from private_panel import observations, stream
from shape_certificate import describe


def matrix(edges):
    graph = np.zeros((22, 22), dtype=int)
    for e in edges:
        i, j = PAIRS[e]
        graph[i, j] = graph[j, i] = 1
    return graph


class Checks(unittest.TestCase):
    def test_ties(self):
        self.assertIsNone(split([4]*231)["edges"])
        self.assertIsNone(split(list(range(231)))["edges"])
        self.assertIsNone(fit([1]+[0]*230, [0]*230+[1])["edges"])

    def test_opaque(self):
        p = np.arange(22)
        q = (7*p+13) % 22
        a = observations(stream(0, 0, 1), 0, p, 800)
        b = observations(stream(0, 0, 1), 0, q, 800)
        np.testing.assert_array_equal(a[:, :22], b[:, q])
        np.testing.assert_array_equal(a[:, 22:], b[:, 22:])
        def measure(row):
            m = Moments()
            m.add(row)
            u = m.pack()
            return scores(u["raw"], u["n"], u["sums"][0], u["cross"][0])
        left, right = measure(a), measure(b)
        for t, (i, j) in enumerate(PAIRS):
            self.assertEqual(left[t], right[PAIRS.index(tuple(sorted((q[i], q[j]))))])

    def test_empirical_product(self):
        data = observations(stream(1, 7, 2), 1, np.arange(22), 97)
        m = Moments()
        m.add(data)
        packed = m.pack()
        for idx, (i, j) in enumerate(combinations(range(22), 2)):
            product = data[:, i]*data[:, j]
            for t in range(4):
                col = data[:, t+22] if t < 3 else np.roll(data[:, 22], 1)
                self.assertEqual(int(packed["cross"][t][idx]),
                                 sum(int(x)*int(y) for x, y in zip(product, col)))

    def test_recovery(self):
        rows_ = read("score.json")["totals"]
        self.assertTrue(all(x["counts"]["three_abstain"] == 32 for x in rows_[:2]))
        last = rows_[-1]["counts"]
        self.assertEqual((last["all_lags"], last["matched_pairs"]), (32, 7392))
        self.assertEqual(last["naive_one"], 0)
        self.assertEqual(last["irregular_rejected"], 32)
        self.assertEqual(last["shifted_abstain"], 32)
        self.assertEqual(last["readings_abstain"], 32)

    def test_lag_and_lifts(self):
        for r in rows("predictions.jsonl"):
            if r["size"] != SIZES[-1]:
                continue
            steps = r["clock"]["targets"]
            self.assertEqual(steps[1], r["tasks"]["two"]["edges"])
            self.assertIsNone(from_three(steps[1]))
            self.assertIsNone(from_two(steps[2]))
            self.assertEqual(len(components(steps[2])), 1)
            a2 = matrix(steps[1])
            for cycle in r["family"]:
                a1 = matrix(cycle)
                np.testing.assert_array_equal(a1 @ a1, a2+2*np.eye(22, dtype=int))
            self.assertIn(steps[0], r["family"])
            self.assertEqual([edge_ids(r["clock"]["order"][::-1], lag)
                              for lag in range(1, 12)], steps)

    def test_anchor_equivariance(self):
        a = read("lifts.json")["cases"]
        self.assertEqual([a[k]["graphs"] for k in ("none", "edge", "neighbors", "full")],
                         [22, 4, 2, 1])
        self.assertEqual(a["none"]["exact"], "0")
        self.assertTrue(all(x == 4 for row in a["none"]["weights"] for x in row))
        gain = [r["gain"]["feedback"] for r in read("transfer.json")["disclosures"]]
        self.assertEqual(gain[0], 0)
        self.assertTrue(all(x < y for x, y in zip(gain, gain[1:])))

    def test_population_gap(self):
        laws = read("contrast.json")["laws"]
        self.assertEqual(laws[0]["gap"], laws[2]["gap"])
        self.assertTrue(all(Fraction(x["gap"]) > 0 for x in laws))

    def test_case_collision(self):
        left, right = (describe(h)[0] for h in (127, 687))
        self.assertEqual(left, (7, 2, 2))
        self.assertEqual(right, (7, 0, 2))
        case = read("transfer.json")["laws"][8]["witness"]
        self.assertEqual([e["h"] for e in case], [127, 687])
        self.assertEqual(case[0]["scores"][:4], case[1]["scores"][:4])
        self.assertNotEqual(max(case[0]["scores"][-2:]), max(case[1]["scores"][-2:]))

    def test_change_of_law(self):
        cases = read("transfer.json")["laws"]
        self.assertEqual(len(cases), 12)
        self.assertEqual(sum(d["sums"]["frozen"] < 0 for d in cases), 8)
        self.assertEqual(sum(d["sums"]["feedback"] > d["sums"]["planned"] for d in cases), 5)
        self.assertTrue(all(x["sums"]["reprice"] >= x["sums"]["initial"] for x in cases))

    def test_signed_statistic(self):
        a = read("shapes.json")["profiles"]
        self.assertEqual(sum(x["multiplicity"] for x in a), 2048)
        self.assertEqual(len({tuple(x["floor_billionths"]) for x in a}), 26)
        self.assertEqual(len({tuple(x["key"][::2]) for x in a}), 20)
        for h in range(2048):
            m, a, b = describe(h)[0]
            self.assertEqual((11-m, b, a), describe(2047-h)[0])
