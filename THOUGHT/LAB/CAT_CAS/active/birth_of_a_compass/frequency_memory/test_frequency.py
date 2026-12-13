"""Check the finite game, both obstructions, timing mass and the protected objective.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
from itertools import product
from math import comb, prod
import unittest

import numpy as np

from history import (ARITY, EDGES, HORIZON, MASKS, POS, REPS,
                     baseline, canonical, family, prepare, read, total, worlds)
from histograms import likelihood
from forward_counts import weights, weighted_counts
from presence import ordered
from counters import CODES, SIX
from literal import brute
from protection import prices
from check_proofs import bind
from history import HOME


class TestCompass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = read("frequency.json")
        cls.p = read("protected.json")
        cls.c = read("counters.json")
        cls.w = read("witness.json")

    def test_cells(self):
        self.assertEqual((len(MASKS), len(REPS), len(set(map(family, MASKS)))), (4096, 752, 3518))
        self.assertEqual(POS.bit_count(), 5)
        self.assertEqual(set(map(int, ARITY.sum(axis=1))), {12})
        self.assertEqual(set(ARITY[28]), {1})
        self.assertEqual(set(ARITY[41]), {1})
        for m in MASKS:
            c, p = canonical(m)
            self.assertEqual(tuple(sorted(p[e] for e in m)), c)
            self.assertEqual(len(worlds(m)), len(worlds(c)))

    def test_prior_counts(self):
        for t in range(6):
            for k in range(min(4, t)+1):
                for d in range(k+1):
                    raw = sum(prod(1+(x < d) for x in row) for row in product(range(k), repeat=t)
                              if len(set(row)) == k)
                    self.assertEqual(ordered(t, k, d), raw)

    def test_compression(self):
        for m in REPS:
            t = len(m)+1 if m else 0
            self.assertTrue(np.array_equal(likelihood(t, m), weights(m, t)))
        self.assertEqual(self.c["labels"], list(SIX))
        self.assertEqual(sum(a for a, b in self.c["sizes"]), comb(31, 12))
        self.assertTrue(all(a >= b for a, b in self.c["sizes"]))
        self.assertEqual(sum(b for a, b in self.c["sizes"]), 93615451)

    def test_integer_guard(self):
        n = 48620
        prefixes = np.full(n, 6*121645100408832000, dtype=np.int64)
        mass = np.full((n, 1), 2**19, dtype=np.int64)
        joint = weighted_counts(prefixes, mass, np.ones((n, 12), dtype=bool))
        self.assertEqual(joint.tolist(), [[n*int(prefixes[0])*2**19]*12])

    def test_short_raw_paths(self):
        self.assertEqual(brute(prepare()), self.f["literal"])

    def test_same_family(self):
        pair = self.f["witness"]["cases"]
        a, b = [pair[k]["prefix"] for k in ("buy", "wait")]
        self.assertEqual(set(a), set(b))
        self.assertNotEqual(sum(CODES[a]), sum(CODES[b]))
        for key, path in self.w["records"].items():
            self.assertTrue(all(r["take"] < r["keep"] for r in path[:-1]))
            self.assertEqual(path[-1]["survivors"], 39)
            self.assertEqual([r["edge"] for r in path[:-1]], pair[key]["prefix"])
            self.assertEqual(path[-1]["edge"], self.f["witness"]["current"])
            self.assertTrue(0 <= path[-1]["take"] <= path[-1]["paths"])
            self.assertNotEqual(path[-1]["take"], path[-1]["keep"])
            self.assertEqual(path[-1]["take"] > path[-1]["keep"], key == "buy")

    def test_same_counters(self):
        pair = self.c["witness"]["cases"]
        a, b = [pair[k] for k in ("buy", "wait")]
        self.assertEqual(a["edge"], b["edge"])
        self.assertEqual(len(a["prefix"]), len(b["prefix"]))
        def touches(path):
            return [sum(v in EDGES[e] for e in path) for v in range(8)]
        self.assertEqual(touches(a["prefix"]), touches(b["prefix"]))
        self.assertNotEqual(family(tuple(a["prefix"])), family(tuple(b["prefix"])))
        self.assertGreater(a["take"], a["keep"])
        self.assertLess(b["take"], b["keep"])

    def test_conservation(self):
        self.assertEqual(sum(self.f["purchases"]), 70*12**HORIZON)
        self.assertEqual(sum(self.f["resolved"]), self.f["totals"]["frequency"]["all"])
        for wins, paths in zip(self.f["resolved"], self.f["purchases"]):
            self.assertTrue(0 <= wins <= paths)
        self.assertEqual(self.f["tape_receipt"]["before"], self.f["tape_receipt"]["after"])
        self.assertEqual(self.f["changes"]["selective"]["worse"], [28, 35, 39, 40, 41])
        for name, data in self.f["policies"].items():
            self.assertEqual(total(data), self.f["totals"][name])
            self.assertTrue(all(0 <= a <= b <= 12**HORIZON for a, b in zip(data, baseline()["oracle"])))

    def test_constraint(self):
        c = self.p["chosen"]
        prior = prices(5, {28: 462, 41: 434})
        self.assertEqual(prior, c["weights"])
        self.assertEqual(sum(c["purchases"]), self.f["paths"])
        self.assertEqual(c["totals"], total(c["by_world"]))
        base = baseline()["selective"]
        self.assertTrue(all(a > b for a, b in zip(c["by_world"], base)))
        self.assertEqual([a-b for a, b in zip(c["by_world"], base)], c["delta"])
        self.assertEqual(sum(a*b for a, b in zip(prior, c["by_world"])), c["weighted_optimum"])
        self.assertEqual(sum((a-5)*b for a, b in zip(prior, base)), self.p["floor_bonus"])
        excess = sum((a-5)*b for a, b in zip(prior, c["delta"]))
        self.assertEqual(excess, self.p["gap_numerator"])
        self.assertLess(excess*1000000, 11*5*self.f["paths"])
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            prices(5, {41: 1})

    def test_binds_proofs(self):
        src = (HOME/"Frequency.lean").read_text()
        bind(src)
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            bind(src.replace("2134971692019010518", "2134971692019010519"))
