"""Cross-check construction, matched worlds, minimality, validation and transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_repair
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 diagnosing and repairing a failed coordinate from fresh comparisons
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from collections import Counter
from functools import reduce
from itertools import combinations
import json
from operator import xor
import unittest

import numpy as np

from correction import (ANCHORS, PAIRS, POINTS, RESERVE, Rule, chart, decisive,
                        factor, propose, validate)
from repair import JOURNAL, PRIOR_RECORDS, RECORDS, RESULT, digest, run, sources
from repair_world import ARMS, STABLE, Bench
from audit_repair import EXTRA, derivative_count


H = (1 << 64)-1
FAMILIAR = ((1 << 256)-1) ^ H
OLD = sum(1 << x for x in range(64, 256) if x & 64)


def mock(needs, false_alarm=False):
    def successors(words, n):
        result = []
        for x in words:
            change = needs(x) ^ (false_alarm and n == 64 and x == 3)
            result.append([64 if change else 128]*n)
        return np.array(result, dtype=np.uint8)
    return successors


class RepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(map(json.loads, RECORDS.read_bytes().splitlines()))
        cls.prior = list(map(json.loads, PRIOR_RECORDS.read_bytes().splitlines()))
        cls.data = json.loads(RESULT.read_bytes())
        cls.extra = json.loads(EXTRA.read_bytes())

    def test_design_and_split(self):
        self.assertEqual(digest(PRIOR_RECORDS), JOURNAL)
        self.assertEqual(digest(RECORDS), self.data["records_sha256"])
        self.assertEqual(sources(), self.data["sha256"])
        self.assertEqual(len(self.rows), 96)
        for row, prev in zip(self.rows, self.prior, strict=True):
            w = chart(int(prev["full"]["support"], 16))
            self.assertEqual(list(w), row["chart"])
            self.assertEqual(set(ANCHORS+PAIRS+RESERVE), set(POINTS))
            self.assertEqual((len(ANCHORS), len(PAIRS), len(RESERVE)), (7, 15, 42))
            purchased = {x for x, _ in prev["devices"]["stress"]["queries"]}
            self.assertTrue(purchased.isdisjoint({w[z] for z in RESERVE}))
            self.assertTrue(all(w[x] ^ w[y] == w[0] ^ w[x ^ y] for x, y in combinations(POINTS, 2)))

    def test_invalid_geometry_and_bad_access(self):
        def denied(*_):
            self.fail("Invalid geometry must halt before purchasing")
        self.assertIsNone(propose("selective", FAMILIAR ^ 1, OLD, denied)[0])
        self.assertIsNone(propose("selective", FAMILIAR ^ 1 ^ (1 << 64), OLD, denied)[0])
        with self.assertRaises(ValueError):
            propose("selective", FAMILIAR, OLD, lambda words, n: np.zeros((len(words), n), np.uint8))
        with self.assertRaises(ValueError):
            propose("wide", FAMILIAR, OLD, lambda words, n: np.zeros((len(words), n-1), np.uint8))

    def test_every_interaction_graph(self):
        # All 2^15 alternating forms. Direct evaluation also checks cancellation
        # of any square terms introduced during elimination.
        parity = [sum(((x & m).bit_count() % 2) << x for x in POINTS) for m in POINTS]
        forms = [0]
        for p in PAIRS:
            i = p & -p
            forms += [v ^ (parity[i] & parity[p ^ i]) for v in forms]
        products = Counter()
        for subset, truth in enumerate(forms):
            rule = factor(Rule(0, 0, ()), [p for j, p in enumerate(PAIRS) if subset >> j & 1])
            actual = reduce(xor, (parity[u] & parity[v] for u, v in rule.products), parity[rule.linear])
            self.assertEqual(actual, truth)
            products[len(rule.products)] += 1
        self.assertEqual(products, {0: 1, 1: 651, 2: 18228, 3: 13888})

    def test_all_three_products_available(self):
        def need(x):
            return sum(x & m == m for m in (3, 12, 48)) % 2
        raw, log = propose("selective", FAMILIAR, OLD, mock(need))
        self.assertEqual(len(log["products"]), 3)
        self.assertEqual(raw ^ OLD, sum(need(x) << x for x in POINTS))
        self.assertEqual(derivative_count([need(x) for x in POINTS]), 64)

    def test_confirmation_corrects_bad_pilot(self):
        buyer = mock(lambda x: 0, false_alarm=True)
        raw, log = propose("selective", FAMILIAR, OLD, buyer)
        cheaper, fast = propose("pilot", FAMILIAR, OLD, buyer)
        self.assertEqual(raw, OLD)
        self.assertEqual(log["witness"], [3])
        self.assertEqual(log["odd"], [])
        self.assertEqual((log["paid"], fast["paid"]), (12224, 4544))
        self.assertNotEqual(raw, cheaper)
        hold = buyer(RESERVE, 128)
        self.assertTrue(validate(raw, FAMILIAR, hold)["passed"])
        self.assertFalse(validate(cheaper, FAMILIAR, hold)["passed"])

    def test_thresholds(self):
        self.assertTrue(decisive([194, 318]))
        self.assertFalse(decisive([195]))
        self.assertFalse(decisive([317]))
        def check(hits):
            data = np.array([[128]*n+[64]*(128-n) for n in hits], dtype=np.uint8)
            return validate(OLD, FAMILIAR, data)["passed"]
        self.assertTrue(check([72]+[100]*41))
        self.assertFalse(check([71]+[100]*41))
        self.assertTrue(check([86]*14+[85]*28))
        self.assertFalse(check([86]*13+[85]*29))

    def test_identical_requests_and_no_retries(self):
        b = Bench(self.prior[3])
        first, twin = b.buyer(0), b.buyer(4)
        for where, n in ((ANCHORS, 512), (PAIRS, 64), (PAIRS, 512)):
            xs = tuple(b.words[z] for z in where)
            np.testing.assert_array_equal(first(xs, n), twin(xs, n))
        with self.assertRaises(ValueError):
            first(tuple(b.words[z] for z in RESERVE), 128)
        b.verify(0)
        with self.assertRaises(ValueError):
            first(xs, n)
        with self.assertRaises(ValueError):
            b.verify(0)

    def test_example_and_restoration(self):
        row, receipt = run(self.prior[3])
        self.assertEqual(json.loads(json.dumps(row)), self.rows[3])
        self.assertEqual(receipt["pre"], receipt["post"])
        self.assertEqual(receipt["before"], receipt["after"])
        self.assertEqual(receipt["phase"]["pre"], receipt["phase"]["post"])
        self.assertEqual(len(receipt["streams"]), len(set(receipt["streams"])))
        log = row["arms"]["original"]["policies"]["selective"]
        self.assertEqual(log["products"], [(4, 32)])
        self.assertEqual(log["linear"], 0)
        self.assertEqual(log["transfer"]["choice"], (6, 153))
        self.assertEqual([row["chart"][z] for z in (0, 4, 32, 36)], [68, 72, 132, 136])
        self.assertEqual(log["votes"]["confirm"][PAIRS.index(36)], 358)

    def test_spectrum_and_sharpness(self):
        d = self.extra["spectrum"]
        h = {int(k): n for k, n in d["histogram"].items()}
        self.assertEqual(sum(h.values()), 2**22)
        self.assertEqual((h[0], min(w for w in h if w), h[5]), (1, 5, 21))
        self.assertEqual(h, {42-w: n for w, n in h.items()})
        self.assertEqual(d["example"], [z for z in RESERVE if not z & 3])
        self.assertEqual(len(d["example"]), 5)
        self.assertGreater(5**128, 2**25 * 3**72 * 7**56)

    def test_profiles_and_blind_failures(self):
        for row, profile in zip(self.rows, self.extra["profiles"], strict=True):
            self.assertEqual(profile, dict(clean=[0, 1], affine=[1, 1], original=[2, 4],
                                           double=[2, 16], deceptive=[5]))
            logs = {a: row["arms"][a]["policies"]["selective"] for a in ARMS}
            for arm in STABLE:
                self.assertTrue(logs[arm]["passed"])
                self.assertEqual(logs[arm]["errors"], 0)
                self.assertEqual(logs[arm]["transfer"]["choice"], row["task"])
            self.assertEqual(logs["deceptive"]["votes"], logs["original"]["votes"])
            self.assertEqual(logs["deceptive"]["table"], logs["original"]["table"])
            self.assertEqual(logs["deceptive"]["holdout_errors"], 8)
            self.assertFalse(logs["deceptive"]["passed"])
            self.assertNotIn("table", logs["sealed"])

    def test_costs_and_forecast_denominators(self):
        for arm in STABLE:
            calls = [r["arms"][arm]["policies"]["selective"] for r in self.rows]
            self.assertEqual(sum(x["paid"] for x in calls), self.data["results"][arm]["selective"]["fit_samples"])
            for band in ("all", "delayed"):
                c = Counter()
                for row, log in zip(self.rows, calls, strict=True):
                    if band == "all" or row["task"][1] > 1:
                        c.update(log["forecast"])
                        c["devices"] += 1
                self.assertEqual(c, self.data["prediction"][arm][band])
        self.assertEqual(self.data["prediction"]["stable"]["all"]["pairs"], 384*128)
        self.assertEqual(self.data["prediction"]["original"]["all"]["pairs"], 96*128)


if __name__ == "__main__":
    unittest.main()
