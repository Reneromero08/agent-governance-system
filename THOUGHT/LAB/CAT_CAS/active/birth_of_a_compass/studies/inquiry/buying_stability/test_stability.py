"""Test family geometry, finite budgets, payment boundaries, proofs and negative controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
import unittest
from itertools import combinations
import numpy as np

from possibilities import (ALL, FAMILY, FEE, HAS, HOME, KEYS, MASS, NO, STOP, YES, borrow, decision,
                           families, lines, read)
from ablation import without
from audit_trials import constrain, family, space
from buy import ARMS, assay, load
from edges import COVER, EDGES, EVEN, ODD, POPS, covers_edges
from horizon import build, capacity
from timing_proof import audit_lean_certificate, dependencies
from trials import LIMIT, WEIGHTS, reuse_control


class Stability(unittest.TestCase):
    def test_borrow(self):
        values = np.arange(256, dtype=np.uint8)
        observed, r = borrow(values, 5)
        self.assertTrue(np.array_equal(values, observed))
        self.assertEqual(r["before"], r["after"])

    def test_reuse(self):
        c = reuse_control()
        self.assertEqual(c["reused"], [0, 8])
        self.assertEqual(c["independent"], [12, 64])

    def test_fee_decision(self):
        for i, s in enumerate(POPS):
            for freq in WEIGHTS:
                def total(menu):
                    return sum(f*(8 if menu & x else 6) for f, x in zip(freq, sorted(s)))
                gain = total(7)-max(map(total, (3, 5, 6)))
                self.assertNotEqual(4*gain, sum(freq))
                self.assertEqual(4*gain > sum(freq), bool(YES >> i & 1))

    def test_space(self):
        for k, sets in enumerate(space()):
            self.assertEqual(set(capacity(k)), sets)
        self.assertEqual(len(families()), 8571)
        self.assertTrue(space()[1] <= set(families()))

    def test_purchases(self):
        for key, subset in zip(KEYS, FAMILY):
            face = 255
            for a, code in enumerate(key):
                if code:
                    face = constrain(face, a, code >= 3, (0, 0, 1, 0, 2, 4)[code])
            self.assertEqual(family(face), subset)

    def test_hidden_data(self):
        policies = load()
        raw = bytes([1, 6, 0, 0, 1, 24]*LIMIT)
        for name in ARMS:
            trace = assay(name, raw, policies)
            altered = bytearray(v ^ (254 if i % 2 else 1) for i, v in enumerate(raw))
            t = -1
            for tag, hit in zip(*[iter(bytes.fromhex(trace[-1]))]*2, strict=True):
                t += int(bool(tag & 8))
                altered[t*6+(tag%8)] = hit
            self.assertEqual(assay(name, bytes(altered), policies), trace)

    def test_deadline(self):
        # No positive-probability decisive history fits nine commands.
        # Ten can expose a four-loss action and a separate all-weak panel.
        for k in (0, 1):
            table, info = build(k, 1, 10)
            self.assertTrue((table[:10, 0, 0] == STOP).all())
            self.assertGreater(sum(info["predicted"][0]), 0)
            for t in range(7):
                self.assertFalse(np.isin(table[t], [1, 3, 5]).any())

    def test_one_slot(self):
        # Known B alone, C alone, and ABC. The two incomplete
        # observations separately leave both decisions possible.
        r = HAS[2] & HAS[4] & HAS[7]
        f, g = family(3), family(10)
        self.assertIsNone(decision(r & f))
        self.assertIsNone(decision(r & g))
        self.assertEqual(decision(r & f & g), 1)
        # Allow 000 among the known profiles. The first reading
        # could be a repeat and no longer forces that intersection.
        r = HAS[2] & HAS[4] & HAS[0]
        self.assertEqual(r & f, r)
        self.assertIsNone(decision(r & f & g))

    def test_removal(self):
        case = read("deadline.json")["results"]["shifted"]["examples"]["one"][0]
        self.assertEqual(decision(without(case["faces"], [])), 0)
        self.assertIsNone(decision(without(case["faces"], case["removed"])))

    def test_parity(self):
        self.assertEqual(len(EDGES), 12)
        for m in COVER:
            self.assertTrue(m >> EVEN & 1 and m >> ODD & 1)
        for s in POPS:
            self.assertTrue(covers_edges(s, POPS[ODD]) and covers_edges(s, POPS[EVEN]))

    def test_price_limit(self):
        info = read("renewal.json")["costs"]
        self.assertEqual(info["balanced"]["adaptive"]["minimum_progress"], "1/8")
        self.assertEqual(info["shifted"]["adaptive"]["minimum_progress"], "1/16")

    def test_one_full_query(self):
        final = read("one_purchase.json")["counts"]["20"]
        d = final["by_world"]
        for a, b, c in zip(d["first"], d["selective"], d["oracle"], strict=True):
            self.assertTrue(0 <= a < b <= c <= 12**20)
        for j in read("edges.json")["difficult"]:
            self.assertLessEqual(2*d["oracle"][j], 12**20)

    def test_proof_checks(self):
        self.assertTrue(audit_lean_certificate("set_option autoImplicit false\naxiom wrong : False"))
        with self.assertRaises(ValueError):
            dependencies("'Timing.neighbors' depends on axioms: [sorryAx]")
        with self.assertRaises(ValueError):
            dependencies("")
